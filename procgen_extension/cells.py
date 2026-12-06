"""The new cells of SimPLe_Procgen.ipynb, and the places where team cells go.

This file is the source of truth for everything in the notebook that is not team code.
build_notebook.py turns it into the notebook; see its docstring for the "# %%" format.
Edit this file and rebuild, rather than editing the notebook.
"""

# %% markdown
# # SimPLe on Procgen
#
# Extension of our Pong notebook (`RL_Final_Project_v2`, "v2" below). On Pong, SimPLe reached about +9 to +10 after 96,000 real steps while model-free PPO stayed at -20.4. This notebook asks whether that advantage holds on a different environment. It runs the same pipeline on games from OpenAI's Procgen benchmark (Cobbe et al., 2020, "the Procgen paper") and compares SimPLe with a PPO baseline at the same budget of real steps.
#
# **How to run**
# 1. Runtime > Change runtime type > L4 GPU.
# 2. Smoke test: keep `SMOKE_TEST = True` in 0.1 and do Runtime > Run all (about 10 minutes). It runs a tiny version of everything and only shows that nothing crashes. It writes to `MyDrive/simple_runs_procgen/smoke`.
# 3. Pilot: set `SMOKE_TEST = False` and `STOP_AFTER_ITERATION = 1`, then Run all. Each SimPLe run stops after its first iteration and prints a report: does the world model move the objects, does it predict rewards and deaths, how long will a full run take.
# 4. Full run: set `STOP_AFTER_ITERATION = None` and Run all. Everything saves to Google Drive (`MyDrive/simple_runs_procgen`) and resumes. If Colab disconnects, reconnect and Run all again: finished work is skipped and unfinished work continues where it stopped.
#
# **Outside Colab.** The notebook also runs on a Linux x86-64 machine with an NVIDIA GPU. It needs a Python environment with `torch`, `numpy`, `gymnasium`, `matplotlib` and `jupyter`; cell 1.1 fetches Procgen itself. Runs are then saved in the folder `simple_runs_procgen_local`, next to where the notebook is run, instead of on Drive. The steps above are the same, and so is resuming: run everything again and finished work is skipped. No cell needs Jupyter, so for a long run the notebook can be turned into a script (`jupyter nbconvert --to script`) and left running.
#
# **Where the code comes from**
# - Sections 2, 3 and 4.1 to 4.7 are our team code from v2. A script copied those cells out of v2 one by one, so they are exactly the code that produced the Pong results. Their explanations are in v2 under the same section numbers. One line of one cell is changed, and it is marked where it happens (1.4).
# - Everything else is new for this extension:
#
# | # | New or changed | Where | Why | Source |
# |---|---|---|---|---|
# | 1 | Procgen environment behind the interface of v2's `SimPLeEnv` | 1 | the only Atari-specific class in v2 | Procgen paper; Procgen source code |
# | 2 | Reward of -1 when an episode ends in failure | 1.3 | Procgen ends the episode on death and pays nothing for it, and SimPLe's imagined episodes never end, so dying would cost the imagined policy nothing | ours |
# | 3 | Layer widths can be scaled (`WIDTH_SCALE`) | 4.8 | a half-width model, to save time | ours |
# | 4 | Evaluation by raw game score on levels never trained on, with many episodes, identical for PPO and SimPLe | 4.9 | every Procgen episode is a different level, so v2's 3 episodes are too few; scores must not include our reward changes | Procgen paper, Sec 2.2 |
# | 5 | World-model checks that need no ball | 4.10 | v2's checks find Pong's ball | ours |
# | 6 | Option to end an imagined episode when a death is predicted (off by default) | 4.11 | to measure what never-ending imagined episodes cost | ours |
# | 7 | The SimPLe loop as a class, `SimPLeRun`, with the game as an argument | 5.3 | v2's `run_simple` reads the game from global variables; same algorithm and numbers | v2 5.2; paper Algorithm 1 |
# | 8 | PPO baseline saved every 6,400 real steps and evaluated like SimPLe | 5.2, 6.5 | so both learning curves are measured the same way | ours |
# | 9 | Run dataset on Drive, and figures comparing PPO with SimPLe | 7 | | |
#
# Our picks and the limitations are collected in Section 8.
#
# **AI disclosure:** the new cells of this notebook were written with Claude (Anthropic) and checked against a stand-in for the Procgen library before being run here. As in v2, comments say which paper section a number comes from, and anything marked **our pick** is not in the paper.

# %% markdown
# ## 0. Settings
# ### 0.1 What to run
# All the switches are here. Nothing below needs editing for a normal run.

# %% code name=settings tags=define
# ---- What to run -------------------------------------------------------------------------
SMOKE_TEST = True               # True: tiny version of everything (about 10 min). False: real runs.
STOP_AFTER_ITERATION = None     # 1 = pilot: every SimPLe run stops after its first iteration. None = all 15.
GAMES = ["bigfish"]             # Procgen games to run. 6.2 surveys the candidates.
SIMPLE_SEEDS = [0]              # one SimPLe run per game and seed (hours each)
PPO_SEEDS = [0, 1, 2]           # one PPO baseline per game and seed (minutes each); 3 seeds as in v2 6.2

# ---- World model -------------------------------------------------------------------------
MODEL_TYPE = "deterministic"    # or "stochastic_paper_code_spatial", the stochastic model of v2 6.5
WIDTH_SCALE = 1.0               # 1.0 = the layer widths of paper App C. 0.5 = half width, to save time.
STOCH_LATENT_WARMUP = 10_000    # v2 6.1; only the stochastic model uses it

# ---- SimPLe ------------------------------------------------------------------------------
ROLLOUT_LEN = 25                # N, the imagined rollout length. 25 as in our final Pong runs (v2 6.3); paper Sec 5: 50.
END_IMAGINED_ON_DEATH = False   # False: imagined episodes never end (paper and v2). True: see 4.11.

# ---- Evaluation --------------------------------------------------------------------------
EVAL_EPISODES = 64              # episodes behind each point of a learning curve
FINAL_EVAL_EPISODES = 200       # episodes behind each final score

# ---- Environment (the fields of EnvConfig, 1.2) ------------------------------------------
ENV_OPTIONS = dict(
    distribution_mode="easy",   # Procgen paper Sec 2.1: the difficulty meant for limited compute
    num_levels=0,               # 0 = unlimited levels: train and test on the full distribution (Procgen paper Sec 2.2)
    use_backgrounds=False,      # black background, so frames are sprites on black as in Pong
    restrict_themes=True,       # one look per kind of object
)

NOTEBOOK_BUILD = "@NOTEBOOK_BUILD_HASH@"          # filled in when the notebook is built; saved with every run
TEAM_NOTEBOOK_SHA256 = "@TEAM_NOTEBOOK_SHA256@"   # the copy of v2 the team cells were taken from

# %% markdown
# ### 0.2 Google Drive
# Every run saves under `MyDrive/simple_runs_procgen`, so nothing is lost when Colab disconnects. v2's folder (`simple_runs`) is never touched. Outside Colab there is no Drive, and runs save in a folder next to where the notebook is run.

# %% code name=drive tags=define
import os
import sys
import time

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = "/content/drive/MyDrive/simple_runs_procgen"
else:
    DRIVE_ROOT = "./simple_runs_procgen_local"     # outside Colab: a folder where the notebook is run
# Each smoke run gets a folder of its own. Runs resume from what is on Drive, so a smoke run that
# reused the last one's folder would skip everything and test nothing.
SMOKE_TAG = time.strftime("%Y%m%d-%H%M%S")
os.makedirs(DRIVE_ROOT, exist_ok=True)
print("saving under:", DRIVE_ROOT)

# %% markdown
# ## 1. Environment
# ### 1.1 Install Procgen and imports
# `pip install procgen` does not work on Colab, or with any Python newer than 3.10: the newest release is built for Python 3.10 and pins `numpy < 2`. The cell below explains the way around it. It does the same on any other Linux x86-64 machine that does not have Procgen yet, and nothing anywhere else.

# %% code name=install_procgen tags=install
import glob
import hashlib
import importlib
import importlib.util
import platform
import subprocess
import zipfile

PROCGEN_VERSION = "0.10.7"
# sha256 of procgen-0.10.7-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl, as listed on pypi.org/project/procgen
PROCGEN_WHEEL_SHA256 = "4b594d14e42f0f2166e59a9e294477b906eb99c90c3343b570b7124cbc865f53"
PROCGEN_DIR = "/content/procgen_pkg" if IN_COLAB else os.path.abspath("./procgen_pkg")
# What gym3 needs in order to be imported. Colab has both already; another machine may not.
GYM3_IMPORT_NEEDS = ("cffi", "imageio")


def procgen_importable() -> bool:
    """True if `import procgen` would already work in this Python."""
    return "procgen" in sys.modules or importlib.util.find_spec("procgen") is not None


def needs_procgen_install(in_colab: bool, system: str, machine: str, already_importable: bool) -> bool:
    """Should this cell fetch Procgen? On Colab always, as in every run so far. On another Linux
    x86-64 machine only if Procgen is not there yet, so an environment that already has it is left
    alone. Anywhere else never: the wheel holds a library built for Linux on x86-64."""
    if in_colab:
        return True
    return system == "Linux" and machine == "x86_64" and not already_importable


def install_procgen():
    """Makes `import procgen` work on Colab, or on another Linux x86-64 machine.

    The only compiled file in Procgen's wheel is a C++ library (libenv.so) that the gym3 package
    loads through cffi. It has no link to the Python version, so the "Python 3.10" label on the
    wheel does not matter. We download OpenAI's own Linux wheel, check that it is the file PyPI
    lists, and unzip it into a folder that is put on the import path. gym3 is pure Python;
    --no-deps stops pip from downgrading numpy for it, so the two packages it needs at import are
    installed by name where they are missing. Procgen also imports `gym`, which Colab already
    has (ensure_gym_registry covers a machine that does not).
    """
    if not os.path.exists(f"{PROCGEN_DIR}/procgen/__init__.py"):      # otherwise already unpacked
        wheel_dir = PROCGEN_DIR + "_whl"
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", f"procgen=={PROCGEN_VERSION}", "--no-deps",
                        "--only-binary=:all:", "--python-version", "3.10", "--platform", "manylinux2014_x86_64",
                        "-d", wheel_dir], check=True)
        (wheel,) = glob.glob(f"{wheel_dir}/procgen-{PROCGEN_VERSION}-*.whl")
        with open(wheel, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        assert digest == PROCGEN_WHEEL_SHA256, f"unexpected procgen wheel (sha256 {digest})"
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(PROCGEN_DIR)
    if importlib.util.find_spec("gym3") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "gym3==0.3.3"], check=True)
    missing = [name for name in GYM3_IMPORT_NEEDS if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    importlib.invalidate_caches()                                     # so this session sees what pip just added


def ensure_gym_registry():
    """When it is imported, Procgen lists its games with the old `gym` package by calling
    gym.envs.registration.register. We never use those names (we build the engine directly, 1.3),
    but the import has to succeed. Colab ships an old gym; if it cannot be imported on this
    runtime, a stand-in that offers just that one function is enough."""
    try:
        from gym.envs.registration import register    # noqa: F401
    except Exception as error:
        print(f"the old gym package does not import here ({type(error).__name__}: {error}); "
              f"using a stand-in for its registry")
        import types
        gym_module, envs, registration = (types.ModuleType(name) for name in ("gym", "gym.envs", "gym.envs.registration"))
        registration.register = lambda *args, **kwargs: None
        gym_module.envs, envs.registration = envs, registration
        sys.modules.update({"gym": gym_module, "gym.envs": envs, "gym.envs.registration": registration})


if needs_procgen_install(IN_COLAB, platform.system(), platform.machine(), procgen_importable()):
    install_procgen()
    if PROCGEN_DIR not in sys.path:
        sys.path.insert(0, PROCGEN_DIR)
    ensure_gym_registry()

# %% code name=imports tags=define
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, replace

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces
from procgen import ProcgenGym3Env

# %% markdown
# ### 1.2 Config
# The Procgen counterpart of v2's `EnvConfig`. The three constants above it are facts about the Procgen engine, read from its source code.

# %% code name=env_config tags=define
# The engine draws every game at this size (procgen/src/game.h: RES_W = RES_H = 64). No option changes it.
PROCGEN_FRAME_SIZE = 64

# Procgen's 15 actions, in its own order (procgen/env.py, get_combos). The last six are keys whose
# meaning depends on the game (fire, for example).
PROCGEN_ACTIONS = ["LEFT+DOWN", "LEFT", "LEFT+UP", "DOWN", "NOOP", "UP", "RIGHT+DOWN", "RIGHT", "RIGHT+UP",
                   "D", "A", "W", "S", "Q", "E"]

# The engine ends an episode after this many steps (procgen/src/game.cpp: timeout = 1000, and the
# games that override it in procgen/src/games/*.cpp).
PROCGEN_TIME_LIMITS = {"bigfish": 6000, "bossfight": 4000, "plunder": 4000, "leaper": 500, "maze": 500}
PROCGEN_DEFAULT_TIME_LIMIT = 1000


def procgen_time_limit(game: str) -> int:
    return PROCGEN_TIME_LIMITS.get(game, PROCGEN_DEFAULT_TIME_LIMIT)


@dataclass
class EnvConfig:
    """Environment settings: the Procgen counterpart of v2's EnvConfig (v2 1.2).

    Procgen needs no frame skip, pooling or downscaling: one engine step is one agent step, and
    frames are already 64x64. Every field except `seed` changes what the data looks like, so a
    saved buffer or policy is only reused when all of them match (_DATA_DEFINING, section 2).
    """
    game: str = "bigfish"
    distribution_mode: str = "easy"       # Procgen paper Sec 2.1: the difficulty meant for limited compute
    num_levels: int = 0                   # 0 = unlimited levels: the full distribution (Procgen paper Sec 2.2)
    start_level: int = 0                  # first level seed when num_levels > 0
    use_backgrounds: bool = False         # False = black background
    restrict_themes: bool = True          # True = one look per kind of object
    use_monochrome_assets: bool = False   # True = plain coloured rectangles instead of sprites
    frame_stack: int = 4                  # SimPLe Sec 3: model and policy see the last 4 frames
    obs_height: int = PROCGEN_FRAME_SIZE  # fixed by the engine; kept so the config describes the data completely
    obs_width: int = PROCGEN_FRAME_SIZE
    clip_rewards: bool = True             # the reward head predicts one of {-1, 0, +1} (SimPLe App C)
    death_penalty: bool = True            # our pick: -1 when an episode ends in failure (training_reward, 1.3)
    seed: int = 0


def make_env_config(game: str) -> EnvConfig:
    """The config for one game, with the options chosen in 0.1."""
    return EnvConfig(game=game, **ENV_OPTIONS)


# Team cells use ENV_CFG as a default argument, so it has to exist. The new code never relies on
# it: this notebook runs several games, so every function is handed the config of its game.
ENV_CFG = make_env_config(GAMES[0])

# %% markdown
# ### 1.3 The Procgen environment
# `SimPLeProcgenEnv` takes the place of v2's `SimPLeEnv`. Three things about Procgen differ from Atari, and the class docstring says how each is handled.
#
# **Our pick: -1 for failing.** In Pong the agent is told when things go wrong: losing a point gives -1. Procgen games mostly do not: when the agent dies, the episode just ends. That is enough for a model-free agent, which loses all future reward. But SimPLe's policy is trained inside the world model, where episodes never end (rollouts are only restarted every N steps, paper Sec 5), so there dying would cost nothing. `training_reward` therefore gives -1 on the step where an episode ends in failure. Both PPO and SimPLe train on this reward. Scores in Section 7 are always the raw game score, without it.

# %% code name=procgen_env tags=define
def training_reward(raw_reward, failed, cfg: EnvConfig):
    """The reward the world model and both agents train on. Takes one step (a float and a bool)
    or arrays of steps, and returns a NumPy value of the same shape.

    SimPLe's reward head has three classes, -1, 0 and +1 (App C), so as in v2 rewards are clipped
    to their sign. Procgen pays between 0.04 and 10 for an event.
    Our pick: a step that ends the episode in failure gives -1, whatever else happened on it.
    """
    reward = np.sign(raw_reward) if cfg.clip_rewards else np.asarray(raw_reward, dtype=np.float64)
    if cfg.death_penalty:
        reward = np.where(failed, -1.0, reward)
    return reward


def make_procgen(cfg: EnvConfig, num: int, rand_seed: int, num_threads: int = 0):
    """Builds a Procgen engine running `num` copies of the game. This is the only place an engine
    is built, so the training env and the evaluator (4.9) cannot drift apart.

    `rand_seed` fixes the sequence of levels each copy plays. Numbers are passed as plain Python
    ints because gym3 rejects NumPy integers.
    """
    return ProcgenGym3Env(num=int(num), env_name=cfg.game, distribution_mode=cfg.distribution_mode,
                          num_levels=int(cfg.num_levels), start_level=int(cfg.start_level),
                          use_backgrounds=bool(cfg.use_backgrounds), restrict_themes=bool(cfg.restrict_themes),
                          use_monochrome_assets=bool(cfg.use_monochrome_assets),
                          rand_seed=int(rand_seed), num_threads=int(num_threads))


class SimPLeProcgenEnv(gym.Env):
    """One Procgen game behind the interface of v2's SimPLeEnv: observations are single RGB frames
    of shape (64, 64, 3), dtype uint8; `reset()` returns `(frame, info)` and `step(a)` returns
    `(frame, reward, terminated, truncated, info)`.

    Three things differ from an Atari env:

    1. Procgen fixes its seed when the engine is built. `reset(seed=s)` therefore builds a new
       engine. Without this, v2's RealVecEnv (3.3) would get 8 envs playing the same levels.
    2. When an episode ends, the engine has already moved on: the frame it returns is the first
       frame of the next level, and the last frame of the finished episode is never drawn. `step`
       returns the previous frame instead (gym3's own Gym wrapper does the same), so the replay
       buffer never follows a stack with a frame from another level. The next `reset()` hands out
       the frame that is waiting.
    3. An episode ends by failure, by completing the level, or at the game's step limit. Only
       failure is penalised (training_reward). The step limit is reported as `truncated` and gets
       no penalty, because a step count cannot be seen in the frames.

    (Procgen itself exports a function called ProcgenEnv, hence the longer name.)
    """

    def __init__(self, cfg: EnvConfig):
        assert (cfg.obs_height, cfg.obs_width) == (PROCGEN_FRAME_SIZE, PROCGEN_FRAME_SIZE), \
            "Procgen frames are always 64x64"
        self.cfg = cfg
        # FrameStack (1.4) and RealVecEnv (3.3) read the spaces before the first reset, so they
        # are set here and the engine is only built in reset().
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(PROCGEN_FRAME_SIZE, PROCGEN_FRAME_SIZE, 3), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(len(PROCGEN_ACTIONS))
        self.time_limit = procgen_time_limit(cfg.game)
        self.level_seeds = []              # every level this env has started (used to check evaluation levels are unseen)
        self._engine = None
        self._next_seed = int(cfg.seed)    # seed for a reset() that is not given one
        self._frame = None                 # newest frame of the running episode
        self._steps = 0                    # steps taken in the running episode
        self._at_episode_start = False

    def _rebuild(self, seed: int):
        self.close()
        self._engine = make_procgen(self.cfg, num=1, rand_seed=seed)
        self._next_seed = seed + 1
        _, observation, first = self._engine.observe()
        assert first[0], "a new engine starts on the first frame of a level"
        self._start_episode(observation)

    def _start_episode(self, observation):
        self._frame = observation["rgb"][0].copy()
        self._steps = 0
        self._at_episode_start = True
        self.level_seeds.append(int(self._engine.get_info()[0]["level_seed"]))

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rebuild(int(seed))
        elif not self._at_episode_start:       # no engine yet, or reset() in the middle of an episode
            self._rebuild(self._next_seed)
        return self._frame.copy(), {"level_seed": self.level_seeds[-1]}

    def step(self, action: int):
        assert self._engine is not None, "call reset() before step()"
        self._engine.act(np.array([int(action)], dtype=np.int32))
        reward, observation, first = self._engine.observe()
        self._steps += 1
        self._at_episode_start = False
        raw_reward, ended = float(reward[0]), bool(first[0])
        level_seed = self.level_seeds[-1]
        level_complete = terminated = truncated = False

        if ended:
            level_complete = bool(self._engine.get_info()[0]["prev_level_complete"])
            truncated = (not level_complete) and self._steps >= self.time_limit
            terminated = not truncated
            frame = self._frame                # the finished episode's last drawn frame (point 2 above)
            self._start_episode(observation)   # the engine is already on the next level
        else:
            frame = self._frame = observation["rgb"][0].copy()

        failed = terminated and not level_complete
        info = {"raw_reward": raw_reward, "level_complete": level_complete, "level_seed": level_seed}
        return frame.copy(), float(training_reward(raw_reward, failed, self.cfg)), terminated, truncated, info

    def close(self):
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        self._at_episode_start = False

# %% markdown
# ### 1.4 Frame stack and `make_env` (team code, one line changed)
# v2's cell, with `SimPLeEnv(cfg)` replaced by `SimPLeProcgenEnv(cfg)` in `make_env`. Nothing else in it is touched.

# %% team b276ec79 patched
# replace: env = SimPLeEnv(cfg) => env = SimPLeProcgenEnv(cfg)

# %% markdown
# ### 1.5 Checks
# What the rest of the pipeline assumes about the environment, tested on the real Procgen engine. If a test fails the notebook stops here.

# %% code name=check_helper tags=define
import unittest


def run_checks(*test_cases):
    """Runs unittest classes inside the notebook, and stops the notebook if a test fails."""
    suite = unittest.TestSuite()
    for case in test_cases:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    assert result.wasSuccessful(), "a check failed: see the report above"

# %% code name=env_checks tags=check
def play_until_done(env, seed, policy_seed=0):
    """Random play from reset(seed) until the episode ends. Returns the frames seen (the reset
    frame first) and the result of the last step."""
    rng = np.random.default_rng(policy_seed)
    frame, _ = env.reset(seed=seed)
    frames = [frame]
    for _ in range(env.unwrapped.time_limit + 1):
        frame, reward, terminated, truncated, info = env.step(int(rng.integers(env.action_space.n)))
        frames.append(frame)
        if terminated or truncated:
            return frames, (reward, terminated, truncated, info)
    raise AssertionError("the episode did not end within the game's step limit")


class TestProcgenEnv(unittest.TestCase):
    """SimPLeProcgenEnv and make_env on the game in GAMES[0]."""

    def setUp(self):
        self.cfg = make_env_config(GAMES[0])

    def test_shapes_and_types(self):
        env = make_env(self.cfg)
        frame, info = env.reset(seed=3)
        self.assertEqual((frame.shape, frame.dtype), ((64, 64, 3), np.uint8))
        self.assertEqual(env.action_space.n, 15)
        frame, reward, terminated, truncated, info = env.step(4)
        self.assertEqual((frame.shape, frame.dtype), ((64, 64, 3), np.uint8))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        stacked, _ = make_env(self.cfg, stack=True).reset(seed=3)
        self.assertEqual((stacked.shape, stacked.dtype), ((4, 3, 64, 64), np.uint8))

    def test_seed_decides_the_level(self):
        env = make_env(self.cfg)
        first, info_a = env.reset(seed=5)
        again, info_b = env.reset(seed=5)
        _, info_c = env.reset(seed=6)
        self.assertTrue((first == again).all())
        self.assertEqual(info_a["level_seed"], info_b["level_seed"])
        self.assertNotEqual(info_a["level_seed"], info_c["level_seed"])
        # Two levels can start with the same picture (bigfish starts every level with the agent
        # alone on screen), so compare whole episodes played with the same actions.
        one, _ = play_until_done(make_env(self.cfg), seed=5)
        other, _ = play_until_done(make_env(self.cfg), seed=6)
        same_episode = len(one) == len(other) and all((a == b).all() for a, b in zip(one, other))
        self.assertFalse(same_episode, "two seeds gave the same episode")

    def test_a_level_replays_identically(self):
        one, last_one = play_until_done(make_env(self.cfg), seed=7)
        two, last_two = play_until_done(make_env(self.cfg), seed=7)
        self.assertEqual(len(one), len(two))
        self.assertTrue(all((a == b).all() for a, b in zip(one, two)))
        self.assertEqual(last_one[:3], last_two[:3])

    def test_episode_end_repeats_the_last_frame_then_reset_gives_the_next_level(self):
        env = make_env(self.cfg)
        frames, (reward, terminated, truncated, info) = play_until_done(env, seed=11)
        self.assertTrue((frames[-1] == frames[-2]).all(),
                        "the frame returned at an episode end must be the previous frame")
        next_frame, next_info = env.reset()
        self.assertNotEqual(next_info["level_seed"], info["level_seed"])
        self.assertTrue((next_frame != frames[-1]).any(), "reset() should hand out the next level's first frame")
        self.assertEqual(env.unwrapped.level_seeds, [info["level_seed"], next_info["level_seed"]])

    def test_training_reward_and_raw_reward(self):
        env = make_env(self.cfg)
        rng = np.random.default_rng(0)
        env.reset(seed=13)
        for _ in range(2_000):
            _, reward, terminated, truncated, info = env.step(int(rng.integers(15)))
            self.assertIn(reward, (-1.0, 0.0, 1.0))
            if terminated and not info["level_complete"]:
                self.assertEqual(reward, -1.0, "failing must give -1")
            elif not (terminated or truncated):
                self.assertEqual(reward, float(np.sign(info["raw_reward"])))
            if terminated or truncated:
                env.reset()



run_checks(TestProcgenEnv)

# %% markdown
# ## 2. Data collection (team code, unchanged)
# `DataConfig`, `ReplayBuffer`, `to_torch` and `collect`, exactly as in v2 2.1 to 2.3. They read every shape from the environment, so they work on 64x64 frames and 15 actions as they are.

# %% team f00c303e

# %% team fa79a4dc

# %% team 3ff99547

# %% markdown
# **New:** two settings of the team code, set for Procgen.

# %% code name=data_config tags=define
# A saved buffer or policy is reused only if every one of these EnvConfig fields matches (v2 2.2).
# The team's list names Pong settings; this is the same rule for the Procgen settings.
_DATA_DEFINING = [f.name for f in fields(EnvConfig) if f.name != "seed"]

# The buffer uses one extra slot per episode (v2 2.2). Pong has about 120 episodes in 96,000 steps.
# Procgen episodes can be a few dozen steps long, so we leave room for one episode every 2 steps.
# 144,000 slots of 64x64 frames are 1.8 GB of memory, less than Pong's 2.5 GB.
EXTRA_SLOTS = 48_000


def make_data_config(steps_per_iter: int, n_iters: int, save_dir: str, seed: int) -> DataConfig:
    """Buffer settings for one run: what v2's loop sets (5.2), plus the larger EXTRA_SLOTS."""
    return replace(DATA_CFG, steps_per_iter=steps_per_iter, n_iters=n_iters, save_dir=save_dir, seed=seed,
                   extra_slots=EXTRA_SLOTS)

# %% markdown
# ## 3. PPO (team code, unchanged)
# `PPOConfig`, `RealVecEnv`, `ActorCritic`, `PPO`, the policy helpers and `ImaginedEnv`, exactly as in v2 3.1 to 3.5. Some docstrings still say "Pong".
#
# Four helpers in the 3.5 cell read the global `ENV_CFG` (`save_checkpoint`, `load_agent`, `evaluate_policy`, `make_ckpt_callback`). With several games in one notebook that would record or check the wrong game, so the new code does not call them: policies are saved and loaded by `RunStore` (5.1), which is handed the game's config.

# %% team 9b6572a0

# %% team 9f275d17

# %% team d09338ae

# %% team b9e8f91d

# %% team f6c58edf

# %% team 0072d7c7

# %% team 10b1bd2b

# %% markdown
# ## 4. World models (team code, unchanged, then the Procgen additions)
# 4.1 to 4.7 are v2's cells: the deterministic model (4.1, 4.2), the stochastic model and both trainers (4.5), the shared helpers (4.6) and the official-code training settings (4.7). The ball validation cell (v2 4.5.6) is left out; 4.10 replaces it.

# %% team 64bb6595

# %% team 4df1bf13

# %% team 0bea1a8c

# %% team a0322d2d

# %% team 92bdd21c

# %% team f19bfd9e

# %% team a19bad05

# %% team 392442b8

# %% team 9ed0a475

# %% team 328f6fab

# %% team 4d0ee533

# %% markdown
# ### 4.8 Model factory with a width scale (new)
# v2's `make_world_model` builds the four model types at the widths of paper App C. `build_world_model` does the same and can multiply every width by `WIDTH_SCALE` (0.1). At 1.0 it builds exactly v2's models.
#
# **A limit of this architecture at 64x64.** Six stride-2 layers take a 64x64 frame down to 1x1 (Pong's 105x80 ends at 2x2). On a 1x1 map, a 3x3 convolution only ever sees zero padding outside its centre, and the same holds for the outer parts of the 4x4 kernels next to the bottleneck. Those weights never receive gradient: about 30% of the model, or 24M of the 82M at full width (4.12 measures the share). The model still learns; its effective size is about 58M. We keep the layers as in App C so that the model is the one from the Pong runs.

# %% code name=build_world_model tags=define
def scaled_widths(width_scale: float) -> dict:
    """The layer widths of paper App C (the defaults of WorldModelConfig, v2 4.1), each multiplied
    by `width_scale`. Our pick: App C gives one size only."""
    spec = WorldModelConfig()

    def scale(width):
        return max(int(round(width * width_scale)), 1)

    return dict(input_width=scale(spec.input_width),
                down_widths=tuple(scale(width) for width in spec.down_widths),
                middle_width=scale(spec.middle_width),
                up_widths=tuple(scale(width) for width in spec.up_widths),
                action_embedding=scale(spec.action_embedding))


def build_world_model(model_type: str, env, width_scale: float = 1.0):
    """v2's make_world_model (4.7) with a width scale: deterministic | stochastic (team version) |
    stochastic_paper_code | stochastic_paper_code_spatial. Shapes are read from `env`.

    Build every model through this function. `WorldModel()` with no config is the Pong model
    (6 actions, 105x80 frames); it would run on Procgen frames and fail only on an action above 5.
    """
    widths = scaled_widths(width_scale)
    if model_type == "deterministic":
        return WorldModel(WorldModelConfig.from_env(env, **widths))
    if model_type == "stochastic":
        return StochasticWorldModel(StochasticWorldModelConfig.from_env(env, **widths))
    if model_type == "stochastic_paper_code":
        return PaperCodeStochasticWorldModel(PaperCodeLatentConfig.from_env(env, **widths))
    if model_type == "stochastic_paper_code_spatial":
        model = PaperCodeStochasticWorldModel(PaperCodeLatentConfig.from_env(env, **widths))
        model.inference_net = SpatialInferenceNet(model.cfg)
        return model
    raise ValueError(model_type)

# %% markdown
# ### 4.9 Evaluation (new)
# v2 scores a policy by playing 3 Pong games and summing the clipped rewards. Neither part carries over. Every Procgen episode is a different level, so a few episodes say little. And the reward we train on is clipped and includes our -1 for failing, so it is not the game's score.
#
# `ProcgenEvaluator` plays many episodes at once and reports the **raw game return**. It follows the Procgen paper's sample-efficiency protocol (Sec 2.2): levels are drawn from the full distribution, here with seeds that no training run uses. PPO and SimPLe policies are evaluated by this one class, on the same levels.

# %% code name=evaluator tags=define
# Seeds for evaluation levels. Training never uses seeds this large: SimPLe collects with
# seed * 1000 + iteration (v2 5.2) and the PPO baseline with seed * 100 + env number (v2 3.3, 6.2).
EVAL_SEED = 1_000_000           # levels behind every point of a learning curve
FINAL_EVAL_SEED = 2_000_000     # levels behind the final scores


class ProcgenEvaluator:
    """Plays `n_episodes` full episodes of one game in a single batched engine.

    - Each copy of the game plays exactly one episode, and only that episode counts. Collecting
      "the first n episodes to finish" from parallel games would favour short episodes.
    - Procgen derives each copy's levels from the seed alone, so two policies evaluated with the
      same seed play the same levels. Their difference can then be measured level by level.
    - Actions are sampled with a random generator of our own. v2's `play_real` samples from
      torch's global generator, so there the number of evaluation episodes changes the training
      that follows; here evaluating leaves training untouched.
    - `agent=None` plays uniformly random actions.
    """

    def __init__(self, env_cfg: EnvConfig, n_episodes: int, seed: int, device: str = DEVICE):
        self.cfg, self.n_episodes, self.seed, self.device = env_cfg, int(n_episodes), int(seed), device
        self.time_limit = procgen_time_limit(env_cfg.game)

    @staticmethod
    def _channels_first(rgb: np.ndarray) -> np.ndarray:
        """(n, H, W, C) from the engine -> a copy shaped (n, C, H, W), the layout FrameStack uses."""
        return np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))

    @torch.no_grad()
    def run(self, agent=None, temperature: float = 1.0) -> dict:
        """Returns per-episode lists: `returns` (raw game score), `training_returns` (sum of the
        reward the agents train on), `lengths`, `solved` and `level_seeds`."""
        n, k = self.n_episodes, self.cfg.frame_stack
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        random_actions = np.random.default_rng(self.seed)
        engine = make_procgen(self.cfg, num=n, rand_seed=self.seed, num_threads=4)
        try:
            _, observation, first = engine.observe()
            assert first.all(), "a new engine starts every copy on the first frame of a level"
            level_seeds = [int(info["level_seed"]) for info in engine.get_info()]
            frames = self._channels_first(observation["rgb"])
            stack = np.repeat(frames[:, None], k, axis=1)       # the first frame k times, like FrameStack.reset()

            playing = np.ones(n, dtype=bool)                    # False once a copy's one episode is over
            returns, training_returns = np.zeros(n), np.zeros(n)
            lengths, solved = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
            n_actions = len(PROCGEN_ACTIONS)

            for _ in range(self.time_limit):                    # the engine ends every episode by then
                if agent is None:
                    actions = random_actions.integers(n_actions, size=n)
                else:
                    logits, _ = agent(torch.as_tensor(stack, device=self.device))
                    probabilities = torch.softmax(logits / temperature, dim=1)
                    actions = torch.multinomial(probabilities, 1, generator=generator).squeeze(1).cpu().numpy()
                engine.act(np.asarray(actions, dtype=np.int32))
                reward, observation, first = engine.observe()
                reward, ended = np.array(reward, dtype=np.float64), playing & np.array(first, dtype=bool)

                lengths[playing] += 1
                complete = np.zeros(n, dtype=bool)
                if ended.any():
                    info = engine.get_info()
                    for i in np.flatnonzero(ended):
                        complete[i] = bool(info[i]["prev_level_complete"])
                # Same rule as SimPLeProcgenEnv.step: failing is ending early without completing the level.
                failed = ended & ~complete & (lengths < self.time_limit)
                # The reward that arrives with the end-of-episode flag belongs to the finished episode.
                returns[playing] += reward[playing]
                training_returns[playing] += training_reward(reward, failed, self.cfg)[playing]
                solved |= ended & complete
                playing &= ~ended
                if not playing.any():
                    break
                stack = np.concatenate([stack[:, 1:], self._channels_first(observation["rgb"])[:, None]], axis=1)
            assert not playing.any(), "an episode ran past the game's step limit"
        finally:
            engine.close()
        return {"n_episodes": n, "seed": self.seed, "temperature": float(temperature),
                "returns": returns.tolist(), "training_returns": training_returns.tolist(),
                "lengths": lengths.tolist(), "solved": solved.astype(int).tolist(), "level_seeds": level_seeds}


def mean_and_error(values) -> tuple:
    """Mean and standard error of the mean."""
    values = np.asarray(values, dtype=np.float64)
    error = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return float(values.mean()), float(error)


def evaluation_path(policy_path: str) -> str:
    """Where the evaluations of a saved policy are kept: next to it, as <name>.eval.json."""
    return policy_path[: -len(".pt")] + ".eval.json"


def evaluate_cached(path: str, kind: str, env_cfg: EnvConfig, get_agent, n_episodes: int, seed: int,
                    temperature: float = 1.0, **describe) -> dict:
    """Evaluates a policy and saves the result in the JSON file `path`, under `kind` ("curve" or
    "final") and the temperature. If the file already holds that evaluation with the same episode
    count and seed, it is returned instead, so nothing is evaluated or counted twice.

    `get_agent` is a function that returns the policy (or None for random play). It is only
    called when an evaluation is needed, so a saved policy is not loaded for nothing.
    `describe` (method, game, run, real steps, ...) is stored in the file for the run dataset (7.1).
    """
    saved = load_json(path, {"evaluations": {}})
    key = f"{kind}_T{temperature:g}"
    entry = saved["evaluations"].get(key)
    if entry is None or (entry["n_episodes"], entry["seed"]) != (n_episodes, seed):
        entry = ProcgenEvaluator(env_cfg, n_episodes, seed).run(get_agent(), temperature)
        entry["kind"] = kind
        saved["evaluations"][key] = entry
        saved.update(describe)
        save_json(saved, path)
    return entry

# %% markdown
# ### 4.10 World-model checks without the ball (new)
# v2 judged a world model by whether Pong's ball was still in its imagined frames (4.5.6), because overall pixel error cannot tell: frames are mostly background, so a model that draws nothing scores well. Procgen has no single ball, so these checks look at every object instead. With `use_backgrounds=False` the background is exactly black, so "object" simply means a pixel that is not dark.
#
# - **Edge score** (one step ahead, from real frames). When an object moves, its leading edge covers background and its trailing edge uncovers it. The score is the smaller of two shares: newly covered pixels that the model also covers, and newly uncovered pixels that the model also uncovers. A model that draws nothing fails the first, a model that smears objects fails the second, and a model that repeats the last frame fails both. All three score 0; a perfect model scores 1.
# - **Overlap** (along an imagined rollout, at steps 1, 5, 10 and N). How well imagined and real objects coincide, allowing 2 pixels of drift, as an F1 score. Next to it we report the same number for the *frozen start frame*, i.e. for a "model" that predicts nothing ever moves. An imagined rollout is useful for as long as it beats that.
# - **Reward head** accuracy on real held-out steps with reward -1, 0 and +1. With our -1 for failing, the -1 row says how often the model sees a death coming. The same scores for the steps the model trained on are printed beside them: right on those and wrong on the held-out ones means the head has memorised its examples. Along the imagined rollouts we also count the real rewards and deaths that the model predicts at the right step, and those it predicts where there was none (v2's count, 4.5.6).
#
# Two things to keep in mind when reading the numbers. Objects that appear at random (a fish entering in bigfish) cannot be predicted by any model, so a perfect model stays below 1 on the overlap. And at step 1 hardly anything has moved more than 2 pixels, so the frozen frame scores close to 1 there; the comparison only means something from about step 5 on. The numbers are compared against the frozen frame and across iterations, not against fixed thresholds from Pong.

# %% code name=rollout_diagnostics tags=define
FOREGROUND_THRESHOLD = 32      # a pixel shows an object if any colour channel is brighter than this
OVERLAP_TOLERANCE = 2          # pixels of drift allowed between an imagined object and the real one


def foreground(frames):
    """frames (..., C, H, W) uint8 -> (..., H, W) bool, True where an object is drawn."""
    return frames.max(dim=-3).values > FOREGROUND_THRESHOLD


def grow(mask, pixels: int):
    """Grows a (B, H, W) bool mask by `pixels` in every direction."""
    if pixels == 0:
        return mask
    return F.max_pool2d(mask[:, None].float(), kernel_size=2 * pixels + 1, stride=1, padding=pixels)[:, 0] > 0


def edge_counts(predicted, real, previous_real) -> np.ndarray:
    """Pixel counts behind the edge score, for a batch of frames (B, C, H, W):
    [newly covered pixels the prediction covers, newly covered pixels,
     newly uncovered pixels the prediction leaves empty, newly uncovered pixels]."""
    covered = foreground(real) & ~foreground(previous_real)
    uncovered = ~foreground(real) & foreground(previous_real)
    drawn = foreground(predicted)
    return np.array([(covered & drawn).sum().item(), covered.sum().item(),
                     (uncovered & ~drawn).sum().item(), uncovered.sum().item()], dtype=np.float64)


def edge_score(counts):
    """The smaller of the two shares in `edge_counts`. None if nothing moved."""
    if counts[1] == 0 or counts[3] == 0:
        return None
    return float(min(counts[0] / counts[1], counts[2] / counts[3]))


def overlap_counts(predicted, real, ignore) -> np.ndarray:
    """Pixel counts behind the overlap score: [real object pixels with a predicted object pixel
    within the tolerance, real object pixels, predicted object pixels with a real one within the
    tolerance, predicted object pixels]. Pixels in `ignore` (B, H, W) are left out of both."""
    real_objects = foreground(real) & ~ignore
    predicted_objects = foreground(predicted) & ~ignore
    return np.array([(real_objects & grow(predicted_objects, OVERLAP_TOLERANCE)).sum().item(), real_objects.sum().item(),
                     (predicted_objects & grow(real_objects, OVERLAP_TOLERANCE)).sum().item(), predicted_objects.sum().item()],
                    dtype=np.float64)


def overlap_score(counts):
    """F1 of the two shares in `overlap_counts`: 1 = the same objects in the same places, 0 = none
    in common. None if the real frame has no moving object."""
    if counts[1] == 0:
        return None
    recall = counts[0] / counts[1]
    precision = counts[2] / counts[3] if counts[3] > 0 else 0.0
    return float(2 * recall * precision / (recall + precision)) if recall + precision > 0 else 0.0


def episode_lengths(buffer) -> np.ndarray:
    """Number of real steps in each episode stored in the buffer."""
    _, episode_of_slot = np.unique(buffer.ep_start[: buffer.size], return_inverse=True)
    return np.bincount(episode_of_slot, weights=buffer.has_trans[: buffer.size]).astype(np.int64)


def short_start_share(buffer, n_steps: int) -> float:
    """Share of the buffer's steps that have fewer than `n_steps` real steps left in their episode.
    Imagined rollouts start from steps drawn uniformly from the buffer (v2 3.5), so this is the
    share of rollouts that run past the point where the real episode ended."""
    lengths = episode_lengths(buffer)
    return float(np.minimum(lengths, n_steps - 1).sum() / max(lengths.sum(), 1))


class RolloutDiagnostics:
    """The checks described in 4.10, on real sequences from the buffer.

    Like v2's `evaluate_rollouts` (4.5.6), the model is rolled forward from real stacks with the
    real actions, feeding on its own predictions as it does inside ImaginedEnv. Held-out episodes
    are used when there are any long enough, otherwise training episodes (v2's rule in
    `pick_validation_split`); the split used is part of every result.
    """

    def __init__(self, buffer, n_sequences: int, length: int, seed: int = 0, n_one_step: int = 256, batch: int = 32):
        self.buffer, self.n_sequences, self.length = buffer, n_sequences, length
        self.seed, self.n_one_step, self.batch = seed, n_one_step, batch

    def _first_split_that_works(self, sample):
        """Calls sample(split) for "holdout", then "train". Returns (split, data) or (None, None)."""
        for split in ("holdout", "train"):
            try:
                return split, sample(split)
            except (AssertionError, ValueError):       # the split has no data of this kind
                continue
        return None, None

    @torch.no_grad()
    def one_step(self, step_fn) -> dict:
        """Edge score one step ahead, from real stacks."""
        split, data = self._first_split_that_works(
            lambda s: self.buffer.sample_batch(self.n_one_step, np.random.default_rng(self.seed), split=s))
        if data is None:
            return {"split": None, "edge_score": None}
        stacks, actions, next_frames, _ = data
        counts = np.zeros(4)
        for start in range(0, len(actions), self.batch):
            chunk = slice(start, start + self.batch)
            stack = torch.from_numpy(stacks[chunk]).to(DEVICE)
            predicted, _ = step_fn(stack, torch.from_numpy(actions[chunk]).to(DEVICE))
            counts += edge_counts(predicted, torch.from_numpy(next_frames[chunk]).to(DEVICE), stack[:, -1])
        return {"split": split, "edge_score": edge_score(counts),
                "covered_share": float(counts[0] / counts[1]) if counts[1] else None,
                "uncovered_share": float(counts[2] / counts[3]) if counts[3] else None}

    @torch.no_grad()
    def rollout(self, step_fn) -> dict:
        """Per-step scores along imagined rollouts of `length` steps. `split` is None if the buffer
        has no real sequence that long (episodes shorter than the rollout)."""
        split, data = self._first_split_that_works(
            lambda s: self.buffer.sample_sequences(self.n_sequences, self.length, np.random.default_rng(self.seed), split=s))
        if data is None:
            return {"split": None}
        start_stack, actions, real_frames, real_rewards = data
        current = torch.from_numpy(start_stack).to(DEVICE)
        real = torch.from_numpy(real_frames).to(DEVICE)                     # (n, length, C, H, W)
        start_frame = current[:, -1]
        # Objects that never move (drawn in the start frame and in every later frame) say nothing
        # about the dynamics, so they are left out of the overlap.
        never_moves = foreground(start_frame) & foreground(real).all(dim=1)
        previous_real = start_frame

        scores = {"pixel_error": [], "moving_pixel_error": [], "overlap": [], "overlap_frozen": []}
        reward_hits = reward_events = false_alarms = 0
        for t in range(self.length):
            predicted, predicted_reward = step_fn(current, torch.from_numpy(actions[:, t]).to(DEVICE))
            real_frame = real[:, t]

            error = (predicted.float() - real_frame.float()).abs()          # the two errors v2 logs
            scores["pixel_error"].append(error.mean().item())
            moved = (real_frame != previous_real).any(dim=1, keepdim=True).expand_as(error)
            scores["moving_pixel_error"].append(error[moved].mean().item() if moved.any() else None)
            scores["overlap"].append(overlap_score(overlap_counts(predicted, real_frame, never_moves)))
            scores["overlap_frozen"].append(overlap_score(overlap_counts(start_frame, real_frame, never_moves)))

            real_reward = torch.from_numpy(real_rewards[:, t]).to(DEVICE)   # reward events, as in v2
            scored = real_reward != 0
            reward_events += scored.sum().item()
            reward_hits += (scored & (predicted_reward == real_reward)).sum().item()
            false_alarms += (~scored & (predicted_reward != 0)).sum().item()

            current = torch.cat([current[:, 1:], predicted[:, None]], dim=1)    # the model feeds on its own frames
            previous_real = real_frame
        return {"split": split, "length": self.length, **scores, "reward_hits": int(reward_hits),
                "reward_events": int(reward_events), "false_alarms": int(false_alarms)}

    @torch.no_grad()
    def reward_accuracy(self, model, n_zero: int = 256) -> dict:
        """For real steps with reward -1, 0 and +1: how often the reward head's most likely class
        is right, and the average probability it gives the right class.

        v2's `reward_head_check` (4.6) scores training and held-out steps together. Here the
        result is for held-out steps when there are any, and the same scores for training steps
        are added under "train". A head that is right on the steps it trained on and wrong on
        held-out ones has memorised its examples. One that is wrong on both has not learned
        the rewards at all."""
        model.eval()
        split = "holdout" if len(self.buffer._valid("holdout")) > 0 else "train"
        report = {"split": split, **self._reward_scores(model, split, n_zero), "train": None}
        if split != "train":
            # The training-step scores were added after the first runs had started. Torch's random
            # state is put back after them, so that a model that draws random numbers when it
            # predicts (the stochastic one) leaves the training that follows exactly as it was.
            cpu_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            report["train"] = self._reward_scores(model, "train", n_zero)
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
        return report

    @torch.no_grad()
    def _reward_scores(self, model, split: str, n_zero: int) -> dict:
        """The scores of reward_accuracy for one split: every step with a reward of -1 or +1, and
        `n_zero` of the steps without one."""
        rng = np.random.default_rng(self.seed)
        valid = self.buffer._valid(split)
        rewards = self.buffer.reward[valid]
        zeros = valid[rewards == 0]
        groups = {"-1": valid[rewards < 0], "0": rng.choice(zeros, size=min(n_zero, len(zeros)), replace=False),
                  "+1": valid[rewards > 0]}
        scores = {}
        for name, target_class in (("-1", 0), ("0", 1), ("+1", 2)):
            indices = groups[name]
            if len(indices) == 0:
                scores[name] = None
                continue
            correct, probability = [], []
            for start in range(0, len(indices), self.batch):
                chunk = indices[start:start + self.batch]
                stack = torch.from_numpy(self.buffer._stack(chunk)).to(DEVICE).float() / 255.0
                _, reward_logits = model(stack, torch.from_numpy(self.buffer.action[chunk]).to(DEVICE))
                p = torch.softmax(reward_logits, dim=1)
                correct.append((p.argmax(dim=1) == target_class).float().cpu())
                probability.append(p[:, target_class].cpu())
            scores[name] = {"n": int(len(indices)), "argmax_correct": float(torch.cat(correct).mean()),
                            "mean_prob": float(torch.cat(probability).mean())}
        return scores

    def measure(self, model) -> dict:
        """All checks for one world model, as one JSON-ready dict."""
        step_fn = make_step_fn(model)                  # most likely frame and reward, as v2's checks use
        return {"one_step": self.one_step(step_fn), "rollout": self.rollout(step_fn),
                "reward_head": self.reward_accuracy(model),
                "short_start_share": short_start_share(self.buffer, self.length)}

# %% markdown
# ### 4.11 Imagined env that can end episodes (new)
# In v2 and in the paper an imagined episode never ends: a rollout runs its N steps whatever happens (paper Sec 5). On Pong that is harmless, because a lost point does not end the game. In Procgen a death ends the episode, so the real game and the imagined one treat it differently: the PPO baseline loses the rest of the episode, while the imagined agent gets -1 and plays on.
#
# `TerminatingImaginedEnv` is v2's `TrackedImaginedEnv` with two additions:
# - It always measures the mismatch: how often a death is predicted, and what share of the imagined reward is collected *after* the first predicted death of a rollout.
# - With `END_IMAGINED_ON_DEATH = True` (0.1) it also acts on it: a predicted -1 ends that agent's imagined episode, and the agent continues from a new real state. This uses the reward head as a "game over" signal, which works here because the candidate games have no other negative reward. **Our pick; off by default**, so the default run is the paper's algorithm.

# %% code name=terminating_imagined_env tags=define
class TerminatingImaginedEnv(TrackedImaginedEnv):
    """v2's TrackedImaginedEnv (4.6), plus the bookkeeping and the option described in 4.11.

    With end_on_death=False it behaves exactly like TrackedImaginedEnv: same frames, same rewards,
    same use of random numbers.
    """

    def __init__(self, step_fn, buffer, n_envs: int, seed: int = 0, end_on_death: bool = False, device: str = DEVICE):
        super().__init__(step_fn, buffer, n_envs, seed=seed, device=device)
        self.end_on_death = end_on_death
        self._dead = torch.zeros(n_envs, dtype=torch.bool, device=device)   # a -1 was predicted earlier in this rollout
        self._gained = self._gained_after_death = 0.0
        self._deaths = self._agent_steps = 0

    def reset(self):
        self._dead[:] = False
        return super().reset()

    def step(self, actions):
        stack, reward, done = super().step(actions)
        gained = reward.clamp(min=0)
        self._gained += float(gained.sum())
        self._gained_after_death += float(gained[self._dead].sum())
        died = reward < 0
        self._deaths += int(died.sum())
        self._agent_steps += reward.numel()
        if self.end_on_death:
            if died.any():                             # restart those agents from real states, like a real env's reset
                fresh = self.buffer.sample_start_states(int(died.sum()), self.rng)
                self.stack[died] = torch.as_tensor(fresh, device=self.device)
            return self.stack, reward, died.cpu().numpy()
        self._dead |= died
        return stack, reward, done

    def death_stats(self) -> dict:
        """Since the last call: predicted deaths per agent step, and the share of the positive
        imagined reward that was collected after a predicted death."""
        stats = {"deaths_per_step": self._deaths / max(self._agent_steps, 1),
                 "reward_after_death_share": (self._gained_after_death / self._gained) if self._gained > 0 else None}
        self._gained = self._gained_after_death = 0.0
        self._deaths = self._agent_steps = 0
        return stats

# %% markdown
# ### 4.12 Checks
# Tests of the new pieces, and of the team code on Procgen data. The evaluator and env tests run on the real engine; the diagnostics and model tests use synthetic tensors. If a test fails the notebook stops here.

# %% code name=pipeline_checks tags=check
class ScriptedAgent:
    """Stands in for a policy in tests: plays a fixed list of actions (then NOOP) in every copy of
    the game, and keeps the stacks it was shown."""

    def __init__(self, actions):
        self.actions, self.seen = list(actions), []

    def __call__(self, stacks):
        step = len(self.seen)
        self.seen.append(stacks.cpu().numpy().copy())
        action = self.actions[step] if step < len(self.actions) else PROCGEN_ACTIONS.index("NOOP")
        logits = torch.full((stacks.shape[0], len(PROCGEN_ACTIONS)), -1e4, device=stacks.device)
        logits[:, action] = 1e4                                       # probability 1 after the softmax
        return logits, torch.zeros(stacks.shape[0], device=stacks.device)


def textured_sprite(seed: int, size: int = 7):
    """A (3, size, size) sprite with random bright colours and a dark outline, like a Procgen sprite."""
    generator = torch.Generator().manual_seed(seed)
    sprite = torch.randint(60, 256, (3, size, size), generator=generator, dtype=torch.uint8)
    sprite[:, 0, :] = sprite[:, -1, :] = sprite[:, :, 0] = sprite[:, :, -1] = 10
    return sprite


def draw_sprites(positions):
    """A black 64x64 frame with one sprite per (row, column) position; sprite i uses texture i."""
    frame = torch.zeros(3, 64, 64, dtype=torch.uint8)
    for index, (row, column) in enumerate(positions):
        sprite = textured_sprite(index)
        frame[:, int(row):int(row) + 7, int(column):int(column) + 7] = sprite
    return frame


def sprite_sequence(n_steps: int, speed_scale: float = 1.0):
    """Frames 0..n_steps of three sprites: one moving 0.6 px per step, one moving 1.4 px per step
    diagonally, one standing still."""
    return torch.stack([draw_sprites([(20, 10 + 0.6 * speed_scale * t),
                                      (40 - 0.5 * speed_scale * t, 45 - 1.4 * speed_scale * t),
                                      (8, 50)]) for t in range(n_steps + 1)])


class TestPipelineOnProcgen(unittest.TestCase):
    """Team code (RealVecEnv, collect, ReplayBuffer) on Procgen data."""

    def setUp(self):
        self.cfg = make_env_config(GAMES[0])

    def test_vectorised_envs_play_different_levels(self):
        vec = RealVecEnv(self.cfg, n_envs=4, seed=0)
        stacks = vec.reset()
        self.assertEqual(stacks.shape, (4, 4, 3, 64, 64))
        levels = [env.unwrapped.level_seeds[-1] for env in vec.envs]
        self.assertEqual(len(set(levels)), 4, "the envs of a RealVecEnv must not all play the same level")

    def test_buffer_never_follows_a_stack_with_another_level(self):
        n_steps = 2_000
        env = make_env(self.cfg, stack=True)
        buffer = ReplayBuffer.from_env(env, make_data_config(n_steps, 1, "unused", seed=0), self.cfg)
        collect(env, random_policy_fn(env.action_space.n, 0), n_steps, buffer, seed=21)
        self.assertEqual(episode_lengths(buffer).sum(), n_steps)
        self.assertEqual(buffer.n_episodes, len(env.unwrapped.level_seeds))
        last_steps = [i for i in range(buffer.size - 1) if buffer.has_trans[i] and not buffer.has_trans[i + 1]]
        if len(last_steps) < 2:
            self.skipTest(f"no episode ended within {n_steps:,} random steps of {self.cfg.game}")
        for i in last_steps[:-1]:           # the very last one is where collection stopped, not an episode end
            self.assertTrue((buffer.frames[i + 1] == buffer.frames[i]).all(),
                            "the frame stored after an episode's last step must repeat the frame before it")


class TestEvaluator(unittest.TestCase):
    """ProcgenEvaluator against the training env."""

    def setUp(self):
        self.cfg = make_env_config(GAMES[0])

    def test_same_levels_stacks_and_scores_as_the_training_env(self):
        seed = 31
        actions = [int(a) for a in np.random.default_rng(5).integers(15, size=procgen_time_limit(self.cfg.game))]
        env = make_env(self.cfg, stack=True)
        stack, _ = env.reset(seed=seed)
        stacks, raw_return, training_return = [stack], 0.0, 0.0
        for action in actions:              # one action per step up to the game's step limit: the episode ends by then
            stack, reward, terminated, truncated, info = env.step(action)
            raw_return += info["raw_reward"]
            training_return += reward
            if terminated or truncated:
                break
            stacks.append(stack)
        self.assertTrue(terminated or truncated)

        agent = ScriptedAgent(actions)
        result = ProcgenEvaluator(self.cfg, n_episodes=1, seed=seed).run(agent)
        self.assertEqual(result["lengths"], [len(stacks)])
        self.assertEqual(result["level_seeds"], [info["level_seed"]])
        self.assertTrue(all((seen[0] == stack).all() for seen, stack in zip(agent.seen, stacks)),
                        "the evaluator must show a policy the same stacks as the training env")
        self.assertAlmostEqual(result["returns"][0], raw_return, places=5)
        self.assertAlmostEqual(result["training_returns"][0], training_return, places=5)

    def test_one_episode_per_copy_on_the_same_levels_for_every_policy(self):
        random_play = ProcgenEvaluator(self.cfg, n_episodes=6, seed=EVAL_SEED).run(None)
        noop_play = ProcgenEvaluator(self.cfg, n_episodes=6, seed=EVAL_SEED).run(ScriptedAgent([]))
        self.assertEqual(random_play["level_seeds"], noop_play["level_seeds"])
        self.assertEqual(len(set(random_play["level_seeds"])), 6)
        for result in (random_play, noop_play):
            self.assertEqual(len(result["returns"]), 6)
            self.assertTrue(all(1 <= length <= procgen_time_limit(self.cfg.game) for length in result["lengths"]))

    def test_repeatable_and_leaves_the_training_random_stream_alone(self):
        agent = ActorCritic((self.cfg.frame_stack, 3, 64, 64), len(PROCGEN_ACTIONS)).to(DEVICE)
        before = torch.get_rng_state()
        cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        first = ProcgenEvaluator(self.cfg, n_episodes=4, seed=EVAL_SEED).run(agent)
        second = ProcgenEvaluator(self.cfg, n_episodes=4, seed=EVAL_SEED).run(agent)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(torch.get_rng_state(), before), "evaluation used torch's global random generator")
        cuda_after = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(cuda_before, cuda_after)))


class TestDiagnostics(unittest.TestCase):
    """Edge score and overlap on synthetic sprites: textured, dark-edged, moving less than 2 px per step."""

    def setUp(self):
        self.frames = sprite_sequence(12)                       # (13, 3, 64, 64)
        self.real, self.previous = self.frames[1:], self.frames[:-1]

    def score(self, predicted):
        return edge_score(edge_counts(predicted, self.real, self.previous))

    def test_edge_score_is_one_for_a_perfect_prediction(self):
        self.assertEqual(self.score(self.real), 1.0)

    def test_edge_score_is_zero_for_the_three_ways_to_cheat(self):
        nothing = torch.zeros_like(self.real)
        frozen = self.previous
        smeared = self.real.clone()
        smeared[grow(foreground(self.real), 2)[:, None].expand_as(smeared)] = 200
        self.assertEqual(self.score(nothing), 0.0, "a model that draws nothing")
        self.assertEqual(self.score(frozen), 0.0, "a model that repeats the last frame")
        self.assertEqual(self.score(smeared), 0.0, "a model that smears every object")
        # ... while overall pixel accuracy barely notices, which is why it is not used (v2 4.5.6):
        self.assertGreater((nothing == self.real).float().mean().item(), 0.95)

    def test_edge_score_drops_when_objects_move_at_the_wrong_speed(self):
        half_speed = sprite_sequence(12, speed_scale=0.5)[1:]
        self.assertLess(self.score(half_speed), 0.5)

    def test_overlap_is_high_only_when_objects_are_where_they_should_be(self):
        start, late = self.frames[0][None], self.frames[10][None]
        never_moves = foreground(start) & foreground(self.frames[1:11]).all(dim=0)[None]
        perfect = overlap_score(overlap_counts(late, late, never_moves))
        frozen = overlap_score(overlap_counts(start, late, never_moves))
        nothing = overlap_score(overlap_counts(torch.zeros_like(late), late, never_moves))
        one_pixel_off = overlap_score(overlap_counts(torch.roll(late, 1, dims=-1), late, never_moves))
        self.assertEqual(perfect, 1.0)
        self.assertEqual(nothing, 0.0)
        self.assertLess(frozen, 0.5, "after 10 steps the start frame should overlap little with the real one")
        self.assertGreater(one_pixel_off, 0.95, "a drift inside the tolerance should not be punished")

    def test_buffer_statistics(self):
        cfg = make_env_config(GAMES[0])
        env = make_env(cfg, stack=True)
        buffer = ReplayBuffer.from_env(env, make_data_config(300, 1, "unused", seed=0), cfg)
        collect(env, random_policy_fn(env.action_space.n, 0), 300, buffer, seed=22)
        lengths = episode_lengths(buffer)
        self.assertEqual((len(lengths), lengths.sum()), (buffer.n_episodes, 300))
        self.assertEqual(short_start_share(buffer, 1), 0.0)
        self.assertEqual(short_start_share(buffer, 10 ** 6), 1.0)


def moving_square_batch(cfg, n_positions: int = 2):
    """The overfitting batch of test_world_model.py, for 64x64 frames and 15 actions: a square sits
    in one of several places and each action moves it differently, so identical stacks need
    different targets and a model that ignored the action could not fit the batch.
    Returns stack (float in [0, 1]), action, next_frame (integer pixels), reward class."""
    size = 8
    moves = [(4 * (a // 3 - 1), 4 * (a % 3 - 1)) for a in range(9)]             # the 9 movement actions
    moves += [(-8, 0), (8, 0), (0, -8), (0, 8), (8, 8), (-8, -8)]               # 6 more, all different
    positions = [(20 + 16 * i, 22 + 12 * i) for i in range(n_positions)]

    def draw(top, left):
        frame = torch.zeros(cfg.frame_channels, cfg.frame_height, cfg.frame_width, dtype=torch.long)
        frame[:, top:top + size, left:left + size] = 200
        return frame

    stacks, actions, next_frames, rewards = [], [], [], []
    for top, left in positions:
        for action, (down, right) in enumerate(moves):
            history = [draw(top, left - 2 * age) for age in reversed(range(cfg.frame_stack))]
            stacks.append(torch.stack(history).float() / 255.0)
            actions.append(action)
            next_frames.append(draw(top + down, left + right))
            rewards.append(action % cfg.reward_classes)
    return torch.stack(stacks), torch.tensor(actions), torch.stack(next_frames), torch.tensor(rewards)


def overfit_moving_square(model, max_steps: int = 1_000, check_every: int = 100, learning_rate: float = 2e-3) -> dict:
    """Trains `model` on the moving-square batch until it has memorised it, or for `max_steps`.
    Returns its accuracy on the square itself (most pixels are black, so whole-frame accuracy
    would say nothing), its reward accuracy, and the steps used. With 15 actions the narrow model
    needs 400 to 800 steps, depending on the seed."""
    stack, action, next_frame, reward = (t.to(DEVICE) for t in moving_square_batch(model.cfg))
    square = next_frame > 0
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    result = {}
    for step in range(1, max_steps + 1):
        model.train()
        frame_logits, reward_logits = model(stack, action)
        loss = F.cross_entropy(frame_logits, next_frame) + F.cross_entropy(reward_logits, reward)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % check_every == 0:
            model.eval()
            with torch.no_grad():
                frame_logits, reward_logits = model(stack, action)
            result = {"steps": step, "loss": loss.item(),
                      "square_accuracy": (frame_logits.argmax(dim=1)[square] == next_frame[square]).float().mean().item(),
                      "reward_accuracy": (reward_logits.argmax(dim=1) == reward).float().mean().item()}
            if result["square_accuracy"] > 0.995 and result["reward_accuracy"] == 1.0:
                break
    return result


def count_untrained_weights(model, n_batches: int = 3) -> tuple:
    """(weights that received no gradient in any of a few random batches, all weights).
    Dropout is switched off so that a zero is caused by the architecture and not by chance."""
    cfg = model.cfg
    model.eval()
    touched = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in model.named_parameters()}
    for _ in range(n_batches):
        batch = cfg.n_actions
        stack = torch.rand(batch, cfg.frame_stack, cfg.frame_channels, cfg.frame_height, cfg.frame_width, device=DEVICE)
        frames = torch.randint(0, cfg.pixel_values, (batch, cfg.frame_channels, cfg.frame_height, cfg.frame_width), device=DEVICE)
        frame_logits, reward_logits = model(stack, torch.arange(batch, device=DEVICE))
        loss = F.cross_entropy(frame_logits, frames) + F.cross_entropy(reward_logits, torch.arange(batch, device=DEVICE) % 3)
        model.zero_grad()
        loss.backward()
        for name, p in model.named_parameters():
            touched[name] |= p.grad != 0
    return sum(int((~t).sum()) for t in touched.values()), sum(t.numel() for t in touched.values())


class TestWorldModelAt64(unittest.TestCase):
    """The team's world model at Procgen's frame size and action count."""
    NARROW = 1 / 12                 # 96 -> 8, 768 -> 64: the model's structure at a width that trains in seconds

    def setUp(self):
        torch.manual_seed(0)
        self.env = make_env(make_env_config(GAMES[0]), stack=True)

    def test_width_scale(self):
        self.assertEqual(scaled_widths(1.0), dict(input_width=96, down_widths=(192, 384, 768, 768, 768, 768),
                                                  middle_width=768, up_widths=(768, 768, 768, 384, 192, 96),
                                                  action_embedding=768))        # paper App C
        self.assertEqual(scaled_widths(0.5)["down_widths"], (96, 192, 384, 384, 384, 384))
        for model_type in ("deterministic", "stochastic_paper_code_spatial"):
            model = build_world_model(model_type, self.env, self.NARROW)
            self.assertEqual((model.cfg.n_actions, model.cfg.frame_height, model.cfg.frame_width), (15, 64, 64))

    def test_output_shapes_and_backward(self):
        model = build_world_model("deterministic", self.env, self.NARROW).to(DEVICE)
        stack = torch.rand(2, 4, 3, 64, 64, device=DEVICE)
        frame_logits, reward_logits = model(stack, torch.tensor([0, 14], device=DEVICE))
        self.assertEqual(tuple(frame_logits.shape), (2, 256, 3, 64, 64))
        self.assertEqual(tuple(reward_logits.shape), (2, 3))
        (frame_logits.mean() + reward_logits.mean()).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertEqual([tuple(t.shape[-2:]) for t in model.encode(stack.flatten(1, 2))],
                         [(64, 64), (32, 32), (16, 16), (8, 8), (4, 4), (2, 2), (1, 1)])

    def test_overfits_a_moving_square(self):
        model = build_world_model("deterministic", self.env, self.NARROW)
        model.cfg.dropout = 0.0
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0                                      # dropout would stop it fitting exactly
        result = overfit_moving_square(model.to(DEVICE))
        print(f"\noverfit: {result['steps']} steps, loss {result['loss']:.4f}, square accuracy "
              f"{result['square_accuracy']:.4f}, reward accuracy {result['reward_accuracy']:.2f}")
        self.assertGreater(result["square_accuracy"], 0.99)
        self.assertEqual(result["reward_accuracy"], 1.0)

    def test_overfitting_batch_needs_the_action(self):
        stack, action, next_frame, _ = moving_square_batch(build_world_model("deterministic", self.env, self.NARROW).cfg)
        self.assertTrue((stack[0] == stack[1]).all() and action[0] != action[1])
        self.assertFalse(torch.equal(next_frame[0], next_frame[1]))

    def test_weights_that_never_train_at_64x64(self):
        model = build_world_model("deterministic", self.env, self.NARROW).to(DEVICE)
        untrained, total = count_untrained_weights(model)
        print(f"\nat 64x64, {untrained:,} of {total:,} weights ({untrained / total:.0%}) never receive gradient")
        self.assertGreater(untrained / total, 0.2, "expected the 1x1 bottleneck to leave outer kernel weights unused (4.8)")
        self.assertLess(untrained / total, 0.4)


run_checks(TestPipelineOnProcgen, TestEvaluator, TestDiagnostics, TestWorldModelAt64)

# %% markdown
# ## 5. Runs (new)
# ### 5.1 Where things are saved
# `RunStore` holds the folder layout on Drive and saves and loads policies. It replaces v2's `save_checkpoint` and `load_agent`, which take the game from a global variable.

# %% code name=run_store tags=define
class RunStore:
    """Knows where everything is saved, and saves and loads policies.

        <root>/<game>/random_policy.eval.json
        <root>/<game>/ppo_baseline/seed<k>/        one PPO baseline (5.2)
        <root>/<game>/simple_<settings>_seed<k>/   one SimPLe run (5.3)
        <root>/dataset/    <root>/figures/         Section 7
        <root>/manifest.json

    A smoke run uses the same layout under <root>/smoke/<time it started>/, so it never resumes
    from, or writes into, a real run or an earlier smoke run.
    """

    def __init__(self, root: str, smoke: bool = False, smoke_tag: str = ""):
        self.smoke = smoke
        self.base = f"{root}/smoke/{smoke_tag}" if smoke else root
        os.makedirs(self.base, exist_ok=True)

    def game_dir(self, game: str) -> str:
        return f"{self.base}/{game}"

    def baseline_dir(self, game: str, seed: int) -> str:
        return f"{self.base}/{game}/ppo_baseline/seed{seed}"

    def simple_dir(self, game: str, name: str, seed: int) -> str:
        return f"{self.base}/{game}/simple_{name}_seed{seed}"

    @property
    def dataset_dir(self) -> str:
        return f"{self.base}/dataset"

    @property
    def figures_dir(self) -> str:
        return f"{self.base}/figures"

    def save_policy(self, ppo, path: str, env_cfg: EnvConfig, **describe):
        """Saves what v2's save_checkpoint (3.5) saves, with the env settings of the game it was
        trained on. `describe` adds facts such as real_steps."""
        save_torch(dict(agent=ppo.agent.state_dict(), obs_shape=tuple(ppo.obs_shape), n_actions=int(ppo.n_actions),
                        env_cfg=asdict(env_cfg), **describe), path)

    def load_policy(self, path: str, env_cfg: EnvConfig):
        """Loads a saved policy for evaluation. Like v2's load_agent, it refuses one that was
        trained with other env settings.

        Building the network draws random numbers for its initial weights, so this is never
        called in the middle of a run: a run evaluates the policy it is holding.
        """
        saved = torch.load(path, map_location=DEVICE, weights_only=False)
        now = asdict(env_cfg)
        different = {k: (saved["env_cfg"].get(k), now[k]) for k in _DATA_DEFINING if saved["env_cfg"].get(k) != now[k]}
        assert not different, f"{path} was made with other env settings (saved, current): {different}"
        agent = ActorCritic(saved["obs_shape"], saved["n_actions"]).to(DEVICE)
        agent.load_state_dict(saved["agent"])
        return agent

    def random_reference(self, env_cfg: EnvConfig, n_episodes: int, kind: str = "curve", seed: int = EVAL_SEED) -> dict:
        """The uniformly random policy on the evaluation levels: the "knows nothing" score of a game."""
        return evaluate_cached(f"{self.game_dir(env_cfg.game)}/random_policy.eval.json", kind, env_cfg, lambda: None,
                               n_episodes, seed, method="random", game=env_cfg.game, run="random_policy",
                               run_seed="", model_type="", width_scale="", real_steps=0, iteration=0)

    def write_manifest(self, settings: dict):
        """Adds a record of this session (notebook build, package versions, settings) to manifest.json."""
        import procgen
        manifest = load_json(f"{self.base}/manifest.json", {"sessions": []})
        manifest["sessions"].append({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "notebook_build": NOTEBOOK_BUILD,
            "team_notebook": TEAM_NOTEBOOK_SHA256, "python": sys.version.split()[0], "numpy": np.__version__,
            "torch": torch.__version__, "procgen": str(getattr(procgen, "__version__", "unknown")).strip(),
            "device": DEVICE, "settings": settings})
        save_json(manifest, f"{self.base}/manifest.json")

# %% markdown
# ### 5.2 PPO baseline
# v2's baseline (6.2) as a class: the same `PPO`, the same `PPO_CFG`, and the same number of real steps as the SimPLe loop. The one addition is that the policy is saved every 6,400 real steps, so that 6.5 can evaluate it at the same points as SimPLe and with the same evaluator.
#
# PPO collects 8 x 128 = 1,024 steps per update, so its saved policies sit at the first update after each multiple of 6,400 (up to 768 steps later than SimPLe's points) and the last one is at 95,232 steps, as in v2. The curves in Section 7 are drawn at the recorded step counts.
#
# The PPO settings are our Atari settings from v2, not the Procgen paper's (64 envs x 256 steps, an IMPALA network, 25M steps; its App D). With 96,000 steps the paper's settings would give fewer than 6 policy updates, so ours are the fairer baseline at this budget, but the scores are not comparable with published Procgen numbers.

# %% code name=baseline_run tags=define
@dataclass
class LoopSettings:
    """The numbers of Algorithm 1, as v2's run_simple sets them (v2 5.2).

    `LoopSettings()` is the real run. `LoopSettings.smoke_test()` is v2's SMOKE_TEST version of
    the same loop: two tiny iterations that only show that nothing crashes.
    """
    n_iters: int = 15                      # Sec 5: 15 iterations
    steps_per_iter: int = 6_400            # Sec 6: 6,400 real steps in each
    model_steps_first: int = 45_000        # Sec 5: 45K world-model training steps in the first iteration
    model_steps_later: int = 15_000        # Sec 5: 15K in each later one
    model_chunk: int = 5_000               # v2: save after this many model steps. It also seeds the batch
                                           # sampler (v2 4.6), so changing it changes the run.
    ppo_updates_per_z: int = 1_000         # Sec 5: z x 1000 PPO epochs per iteration
    ppo_z: dict = field(default_factory=lambda: {8: 2, 12: 2, 15: 3})   # Sec 5: z = 2 in iterations 8 and 12, 3 in 15
    ppo_agents: int = 16                   # Sec 5: 16 parallel agents
    ppo_gamma: float = 0.95                # Sec 5
    check_sequences: int = 32              # v2: real sequences behind the world-model checks
    eval_episodes: int = 64                # our pick: real episodes after each iteration (v2 plays 3 Pong games)
    smoke: bool = False

    @classmethod
    def smoke_test(cls):
        return cls(n_iters=2, steps_per_iter=300, model_steps_first=20, model_steps_later=10, model_chunk=10,
                   ppo_updates_per_z=2, ppo_z={}, ppo_agents=4, check_sequences=4, eval_episodes=4, smoke=True)


class BaselineRun:
    """Model-free PPO on the real game, for one game and one seed (v2 6.2)."""

    def __init__(self, env_cfg: EnvConfig, seed: int, store: RunStore, loop: LoopSettings = None):
        self.env_cfg, self.seed, self.store = env_cfg, seed, store
        loop = loop or (LoopSettings.smoke_test() if store.smoke else LoopSettings())
        self.run_dir = store.baseline_dir(env_cfg.game, seed)
        self.results_path = f"{self.run_dir}/results.json"
        if loop.smoke:                     # v2's smoke numbers for the baseline (6.2)
            self.budget, self.save_every = 1_024, 512
            self.ppo_cfg = replace(PPO_CFG, n_envs=4, n_steps=128, seed=seed)
        else:                              # the same real steps as the SimPLe loop
            self.budget, self.save_every = loop.n_iters * loop.steps_per_iter, loop.steps_per_iter
            self.ppo_cfg = replace(PPO_CFG, seed=seed)

    @property
    def done(self) -> bool:
        return os.path.exists(self.results_path)

    def run(self) -> str:
        """Trains, saving the policy along the way. A run takes minutes, so it is not resumed
        part-way: a finished seed is skipped, an unfinished one starts again. Returns the run folder."""
        if self.done:
            print(f"{self.env_cfg.game}, PPO seed {self.seed}: already done, skipping")
            return self.run_dir
        env = RealVecEnv(self.env_cfg, self.ppo_cfg.n_envs, budget=self.budget, seed=self.seed * 100)
        ppo = PPO(env.obs_shape, env.n_actions, self.ppo_cfg)
        last_update = self.budget // (self.ppo_cfg.n_envs * self.ppo_cfg.n_steps)
        saved, next_mark = [], [self.save_every]

        def save_at_marks(ppo_, info):
            # The policy after the last update is saved below as policy_final.pt.
            if info["real_steps"] >= next_mark[0] and info["update"] < last_update:
                file = f"policy_step{info['real_steps']:07d}.pt"
                self.store.save_policy(ppo_, f"{self.run_dir}/{file}", self.env_cfg, real_steps=info["real_steps"])
                saved.append({"real_steps": info["real_steps"], "file": file})
                while next_mark[0] <= info["real_steps"]:
                    next_mark[0] += self.save_every

        t0 = time.time()
        ppo.learn(env, self.budget, callback=save_at_marks)
        self.store.save_policy(ppo, f"{self.run_dir}/policy_final.pt", self.env_cfg, real_steps=env.real_steps)
        save_json({"game": self.env_cfg.game, "seed": self.seed, "real_steps": env.real_steps,
                   "seconds": time.time() - t0, "ppo_cfg": asdict(self.ppo_cfg), "checkpoints": saved,
                   "train_curve": env.episode_returns,      # training reward per episode, as v2 logged it
                   "level_seeds": [level for e in env.envs for level in e.unwrapped.level_seeds]},
                  self.results_path)
        print(f"{self.env_cfg.game}, PPO seed {self.seed}: {env.real_steps:,} real steps in {time.time() - t0:.0f}s")
        return self.run_dir

# %% markdown
# ### 5.3 One full SimPLe run
# `SimPLeRun` is v2's `run_simple` (5.2), which is paper Algorithm 1, restructured as a class with one method per phase. The algorithm and its numbers are unchanged:
# - 15 iterations of 6,400 real steps. Iteration 1 collects with the untrained agent, later ones with the latest policy.
# - World model: 45K training steps in iteration 1, 15K after, with v2's official-code settings (4.7).
# - PPO inside the model: 16 agents, rollouts of N steps from real states, gamma 0.95, z x 1,000 updates.
#
# What differs from `run_simple`:
# - The game's config, the Drive folder and the width are arguments, not global variables.
# - After each iteration the policy is scored by `ProcgenEvaluator` (4.9) and the model by `RolloutDiagnostics` (4.10), instead of 3 Pong games and the ball checks.
# - Saving: v2 writes the weights (`state.pt`) and the progress (`progress.json`) as two files, one after the other. If Colab disconnects between the two writes, the resumed run repeats a model chunk or a PPO phase on weights that already include it. Here the progress is saved inside `state.pt`, and torch's random state with it, so a resumed run continues from the same weights and the same point in the random stream. (`progress.json` is still written, as a copy to read.)
# - A run folder remembers its settings and refuses to continue under different ones.
#
# To check that the restructuring kept the algorithm, we ran v2's own `run_simple` and `SimPLeRun` side by side on a stand-in game with the same seed: the policies after the first iteration are identical bit for bit. After that the two runs differ by design, because v2's real-game evaluation draws from the same random stream as training and ours does not.

# %% code name=simple_run tags=define
# Marks in the per-iteration report. Our picks; Section 8 says what they rest on.
EDGE_SCORE_OK = 0.5        # world model moves the objects one step ahead
REWARD_PROB_OK = 0.2       # reward head gives real reward events at least this probability (v2 used 0.20 for points)


class SimPLeRun:
    """One full SimPLe run on one game (paper Algorithm 1; v2 5.2). Saves after every phase and
    resumes where it stopped."""

    def __init__(self, env_cfg: EnvConfig, seed: int, store: RunStore, model_type: str = "deterministic",
                 width_scale: float = 1.0, rollout_len: int = 25, train_settings_name: str = "paper_code",
                 reward_mode: str = "argmax", latent_warmup: int = None, end_imagined_on_death: bool = False,
                 loop: LoopSettings = None):
        self.env_cfg, self.seed, self.store = env_cfg, seed, store
        self.loop = loop or (LoopSettings.smoke_test() if store.smoke else LoopSettings())
        self.model_type, self.reward_mode, self.end_imagined_on_death = model_type, reward_mode, end_imagined_on_death
        self.train_settings = TRAIN_SETTINGS[train_settings_name]
        self.rollout_len = rollout_len
        if self.loop.smoke:                # as v2's smoke test: short rollouts and short schedules
            self.rollout_len = min(rollout_len, 10)
            self.train_settings = replace(self.train_settings, ramp_steps=10,
                                          lr_warmup_steps=min(self.train_settings.lr_warmup_steps, 5))
        if end_imagined_on_death:
            assert reward_mode == "argmax" and env_cfg.death_penalty and env_cfg.game != "fruitbot", \
                "ending imagined episodes on a predicted -1 needs -1 to mean failure and nothing else (4.11)"

        name = f"{model_type}_w{width_scale:g}_N{self.rollout_len}"
        name += f"_warmup{latent_warmup // 1000}k" if latent_warmup is not None else ""
        name += "_endondeath" if end_imagined_on_death else ""
        self.run_dir = store.simple_dir(env_cfg.game, name, seed)
        self.state_path, self.progress_path = f"{self.run_dir}/state.pt", f"{self.run_dir}/progress.pt"
        self.log_path = f"{self.run_dir}/log.json"
        # What defines this run. Saved in the run folder and compared on resume. The number of
        # evaluation episodes is left out: it changes what is measured, not what is trained.
        algorithm = {k: v for k, v in asdict(self.loop).items() if k != "eval_episodes"}
        self.settings = json.loads(json.dumps(dict(            # through JSON, so it compares equal to a saved copy
            game=env_cfg.game, env={k: getattr(env_cfg, k) for k in _DATA_DEFINING}, seed=seed,
            model_type=model_type, width_scale=width_scale, rollout_len=self.rollout_len,
            train_settings=asdict(self.train_settings), reward_mode=reward_mode, latent_warmup=latent_warmup,
            end_imagined_on_death=end_imagined_on_death, loop=algorithm)))
        print(f"{env_cfg.game}: model {model_type} (width x{width_scale:g}), rollout length N = {self.rollout_len}, "
              f"seed {seed}\nrun folder: {self.run_dir}")

        self.data_cfg = make_data_config(self.loop.steps_per_iter, self.loop.n_iters, self.run_dir, seed)
        self.real_env = make_env(env_cfg, stack=True)

        # The order below is v2's and it matters. PPO.__init__ reseeds torch (v2 3.4), so the
        # agent's first weights depend only on the seed, and the world model's on what was drawn
        # before. Building PPO first, or anything else in between, would start a different run.
        torch.manual_seed(seed)
        self.world_model = build_world_model(model_type, self.real_env, width_scale).to(DEVICE)
        if isinstance(self.world_model, PaperCodeStochasticWorldModel):
            warmup = 10 if self.loop.smoke else latent_warmup          # v2: the smoke test shrinks the latent warmups
            if warmup is not None:
                self.world_model.cfg.discretize_warmup_steps = self.world_model.cfg.latent_rnn_warmup_steps = warmup
        self.wm_optimizer = make_wm_optimizer(self.world_model, self.train_settings)
        self.is_stochastic = isinstance(self.world_model, StochasticWorldModel)
        ppo_cfg = replace(PPO_CFG, n_envs=self.loop.ppo_agents, n_steps=self.rollout_len, reset_each_rollout=True,
                          gamma=self.loop.ppo_gamma, seed=seed)
        self.ppo = PPO(self.real_env.observation_space.shape, self.real_env.action_space.n, ppo_cfg)
        self._resume()

    # ---- saving and resuming ---------------------------------------------------------------
    def _resume(self):
        """Loads whatever an earlier session saved in the run folder."""
        saved_settings = load_json(f"{self.run_dir}/settings.json")
        if saved_settings is not None and saved_settings != self.settings:
            different = {k: (saved_settings.get(k), v) for k, v in self.settings.items() if saved_settings.get(k) != v}
            raise ValueError(f"{self.run_dir} was started with other settings (saved, current): {different}. "
                             f"Change them back, or remove the folder to start this run again.")
        save_json(self.settings, f"{self.run_dir}/settings.json")

        records = []                       # progress records found on disk; the newest one wins
        if os.path.exists(self.state_path):
            state = torch.load(self.state_path, map_location=DEVICE, weights_only=False)
            self.world_model.load_state_dict(state["world_model"])
            self.wm_optimizer.load_state_dict(state["wm_optimizer"])
            self.ppo.agent.load_state_dict(state["agent"])
            self.ppo.opt.load_state_dict(state["agent_optimizer"])
            records.append(state["progress"])
            del state
        if os.path.exists(self.progress_path):
            records.append(torch.load(self.progress_path, map_location="cpu", weights_only=False))
        if records:
            # progress.pt is newer than state.pt when the weights have not changed since (after
            # collecting, say). It is older only if a save was cut off between the two files, and
            # then the record inside state.pt, which matches the weights, is the right one.
            record = max(records, key=lambda r: r["save_counter"])
            torch.set_rng_state(record.pop("torch_rng").cpu())
            cuda_rng = record.pop("cuda_rng")
            if cuda_rng is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in cuda_rng])
            self.progress = record
        else:
            self.progress = {"iteration": 0, "phase": "done", "model_steps_done": 0, "global_step": 0,
                             "buffer_file": None, "seconds": {}, "save_counter": 0}

        if self.progress["buffer_file"]:
            self.buffer = ReplayBuffer.load(f"{self.run_dir}/{self.progress['buffer_file']}", self.data_cfg, self.env_cfg)
        else:
            self.buffer = ReplayBuffer.from_env(self.real_env, self.data_cfg, self.env_cfg)
        self.log = load_json(self.log_path, {"settings": self.settings, "notebook_builds": [], "iterations": []})
        if NOTEBOOK_BUILD not in self.log["notebook_builds"]:
            self.log["notebook_builds"].append(NOTEBOOK_BUILD)
        print(f"resuming at iteration {self.progress['iteration']}, phase '{self.progress['phase']}'"
              if self.progress["iteration"] else "starting a new run")

    def _progress_record(self) -> dict:
        """Progress plus torch's random state: everything needed to continue exactly from here."""
        return {**self.progress, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

    def _save_progress(self, **changes):
        """Saves the progress alone. For points where the weights are the ones already on disk."""
        self.progress.update(changes)
        self.progress["save_counter"] += 1
        save_torch(self._progress_record(), self.progress_path)
        save_json(self.progress, f"{self.run_dir}/progress.json")       # a copy to read; never loaded

    def _save_state(self, **changes):
        """Saves weights, optimizers and progress together, in one file."""
        self.progress.update(changes)
        self.progress["save_counter"] += 1
        save_torch({"world_model": self.world_model.state_dict(), "wm_optimizer": self.wm_optimizer.state_dict(),
                    "agent": self.ppo.agent.state_dict(), "agent_optimizer": self.ppo.opt.state_dict(),
                    "progress": self._progress_record()}, self.state_path)
        save_torch(self._progress_record(), self.progress_path)
        save_json(self.progress, f"{self.run_dir}/progress.json")

    def policy_path(self, iteration: int) -> str:
        return f"{self.run_dir}/policy_iter{iteration:02d}.pt"

    def describe(self, iteration: int) -> dict:
        """The facts stored with an evaluation of this run's policy after `iteration` (for 7.1)."""
        return dict(method="simple", game=self.env_cfg.game, run=os.path.basename(self.run_dir), run_seed=self.seed,
                    model_type=self.model_type, width_scale=self.settings["width_scale"],
                    real_steps=iteration * self.loop.steps_per_iter, iteration=iteration)

    # ---- the four phases of an iteration (Algorithm 1) -------------------------------------
    def collect_phase(self, it: int):
        """1. Play the real game with the current policy and add the steps to the buffer."""
        t0 = time.time()
        env = self.real_env.unwrapped
        levels_before = len(env.level_seeds)
        collect(self.real_env, make_policy_fn(self.ppo.agent), self.loop.steps_per_iter, self.buffer,
                seed=self.seed * 1_000 + it)
        new_file, old_file = f"buffer_iter{it:02d}.npz", self.progress["buffer_file"]
        save_buffer(self.buffer, f"{self.run_dir}/{new_file}")
        save_json(env.level_seeds[levels_before:], f"{self.run_dir}/levels_iter{it:02d}.json")
        self.progress["seconds"]["collect"] = time.time() - t0
        self._save_progress(phase="collected", buffer_file=new_file)
        if old_file and old_file != new_file and os.path.exists(f"{self.run_dir}/{old_file}"):
            os.remove(f"{self.run_dir}/{old_file}")                    # keep only the newest buffer, as v2 does
        print(self.buffer.summary())

    def model_phase(self, it: int):
        """2. Train the world model on everything collected so far."""
        target = self.loop.model_steps_first if it == 1 else self.loop.model_steps_later
        seconds = self.progress["seconds"]

        def after_chunk(steps_done, global_step):
            seconds["model"] = seconds.get("model", 0) + time.time() - after_chunk.t
            after_chunk.t = time.time()
            self._save_state(phase="model", model_steps_done=steps_done, global_step=global_step)
        after_chunk.t = time.time()

        train_model_in_chunks(self.world_model, self.wm_optimizer, self.buffer, target,
                              self.progress["model_steps_done"], self.progress["global_step"], (self.seed, it),
                              after_chunk, self.loop.model_chunk, settings=self.train_settings)
        self._save_progress(phase="model_trained")

    def policy_phase(self, it: int):
        """3. Train the policy with PPO inside the world model."""
        t0 = time.time()
        updates = self.loop.ppo_updates_per_z * self.loop.ppo_z.get(it, 1)
        imagined = TerminatingImaginedEnv(make_world_model_step_fn(self.world_model, self.reward_mode), self.buffer,
                                          n_envs=self.loop.ppo_agents, seed=self.seed * 1_000 + it,
                                          end_on_death=self.end_imagined_on_death)
        curve = []
        report_every = max(updates // 10, 1)

        def ppo_progress(ppo_, info):
            if info["update"] % report_every == 0:
                curve.append(imagined.take_mean())
                print(f"  PPO update {info['update']:,}/{updates:,}: imagined reward per step {curve[-1]:+.4f}, "
                      f"entropy {info['entropy']:.2f}, {time.time() - t0:.0f}s")

        print(f"  PPO in the model: {updates:,} updates x {self.loop.ppo_agents} agents x {self.rollout_len} steps")
        self.ppo.learn(imagined, updates * self.loop.ppo_agents * self.rollout_len, callback=ppo_progress)
        self.progress["seconds"]["ppo"] = time.time() - t0
        self._save_state(phase="ppo_trained", imagined_curve=curve, entropy=self.ppo.history[-1]["entropy"],
                         death_stats=imagined.death_stats())
        self.store.save_policy(self.ppo, self.policy_path(it), self.env_cfg, real_steps=int(self.buffer.steps), iteration=it)

    def check_phase(self, it: int):
        """4. Score the policy on the real game and the world model on real sequences."""
        t0 = time.time()
        if not os.path.exists(self.policy_path(it)):       # a disconnect right after the PPO phase can leave it missing
            self.store.save_policy(self.ppo, self.policy_path(it), self.env_cfg,
                                   real_steps=int(self.buffer.steps), iteration=it)
        evaluation = evaluate_cached(
            evaluation_path(self.policy_path(it)), "curve", self.env_cfg, lambda: self.ppo.agent,
            self.loop.eval_episodes, EVAL_SEED, **self.describe(it))
        random_reference = self.store.random_reference(self.env_cfg, self.loop.eval_episodes)
        checks = RolloutDiagnostics(self.buffer, self.loop.check_sequences, self.rollout_len).measure(self.world_model)
        bits = None
        if self.is_stochastic:
            print("  latent bits (team check_bits, v2 4.5.7):")
            bits = check_bits(self.world_model, self.buffer, n_examples=32)

        curve = self.progress.get("imagined_curve") or [0.0]
        mean_return, error = mean_and_error(evaluation["returns"])
        self.progress["seconds"]["checks"] = time.time() - t0
        entry = {"iteration": it, "real_steps": int(self.buffer.steps), "rollout_len": self.rollout_len,
                 "real_return": mean_return, "real_return_error": error,
                 "real_length": float(np.mean(evaluation["lengths"])), "solved_share": float(np.mean(evaluation["solved"])),
                 "eval_episodes": evaluation["n_episodes"], "checks": checks, "bits": bits,
                 "imagined_curve": curve, "imagined_first": float(curve[0]), "imagined_last": float(curve[-1]),
                 "death_stats": self.progress.get("death_stats"), "entropy": self.progress.get("entropy"),
                 "seconds": dict(self.progress["seconds"])}
        self.log["iterations"] = [e for e in self.log["iterations"] if e["iteration"] != it] + [entry]
        save_json(self.log, self.log_path)
        self.print_report(entry, random_reference)
        self._save_progress(phase="done")

    # ---- the loop ---------------------------------------------------------------------------
    def run(self, stop_after_iteration: int = None) -> str:
        """Runs the iterations that are not done yet. Returns the run folder."""
        if self.loop.smoke:
            stop_after_iteration = None                    # as in v2: a smoke test always runs both tiny iterations
        first = self.progress["iteration"] + (1 if self.progress["phase"] == "done" else 0)
        for it in range(first, self.loop.n_iters + 1):
            if stop_after_iteration is not None and it > stop_after_iteration:
                print(f"\nPilot done: stopped after iteration {stop_after_iteration}. If the report looked promising, "
                      f"set STOP_AFTER_ITERATION = None and run again to continue at iteration {it}.")
                break
            print(f"\n########## {self.env_cfg.game}: iteration {it} of {self.loop.n_iters} ##########")
            if self.progress["iteration"] != it:
                self._save_progress(iteration=it, phase="start", model_steps_done=0, seconds={})
            if self.progress["phase"] == "start":
                self.collect_phase(it)
            if self.progress["phase"] in ("collected", "model"):
                self.model_phase(it)
            if self.progress["phase"] == "model_trained":
                self.policy_phase(it)
            if self.progress["phase"] == "ppo_trained":
                self.check_phase(it)
        else:
            print(f"\n{self.env_cfg.game}: all {self.loop.n_iters} iterations done.")
        return self.run_dir

    # ---- reporting --------------------------------------------------------------------------
    def estimated_hours(self) -> float:
        """Time for all iterations, extrapolated from the ones in the log."""
        done, loop = self.log["iterations"], self.loop

        def model_steps(it):
            return loop.model_steps_first if it == 1 else loop.model_steps_later

        def ppo_updates(it):
            return loop.ppo_updates_per_z * loop.ppo_z.get(it, 1)

        per_model_step = sum(e["seconds"].get("model", 0) for e in done) / sum(model_steps(e["iteration"]) for e in done)
        per_ppo_update = sum(e["seconds"].get("ppo", 0) for e in done) / sum(ppo_updates(e["iteration"]) for e in done)
        other = float(np.mean([e["seconds"].get("collect", 0) + e["seconds"].get("checks", 0) for e in done]))
        total = sum(per_model_step * model_steps(it) + per_ppo_update * ppo_updates(it) + other
                    for it in range(1, loop.n_iters + 1))
        return total / 3600

    def print_report(self, entry: dict, random_reference: dict):
        """The per-iteration report: v2's "promising?" list (5.2) with the ball line replaced."""
        def shown(value, digits=2):
            return "no data" if value is None else f"{value:.{digits}f}"

        one_step, rollout, reward_head = (entry["checks"][k] for k in ("one_step", "rollout", "reward_head"))
        edge = one_step["edge_score"]
        step = min(10, self.rollout_len)
        has_rollout = rollout["split"] is not None
        overlap = rollout["overlap"][step - 1] if has_rollout else None
        frozen = rollout["overlap_frozen"][step - 1] if has_rollout else None
        events = [reward_head[k] for k in ("-1", "+1") if reward_head[k] is not None]
        event_prob = sum(r["mean_prob"] * r["n"] for r in events) / sum(r["n"] for r in events) if events else None
        random_mean, random_error = mean_and_error(random_reference["returns"])
        margin = 2 * float(np.hypot(entry["real_return_error"], random_error))      # two standard errors of the difference

        checks = [
            (f"world model moves the objects one step ahead (edge score >= {EDGE_SCORE_OK:.2f})",
             edge is not None and edge >= EDGE_SCORE_OK, shown(edge)),
            (f"imagined frames beat a frozen frame at step {step} (object overlap)",
             overlap is not None and frozen is not None and overlap > frozen, f"{shown(overlap)} vs {shown(frozen)}"),
            (f"reward head sees rewards and deaths coming (avg prob of the real class >= {REWARD_PROB_OK:.2f})",
             event_prob is not None and event_prob >= REWARD_PROB_OK, shown(event_prob)),
            ("PPO's imagined reward went up during training",
             entry["imagined_last"] > entry["imagined_first"],
             f"{entry['imagined_first']:+.4f} -> {entry['imagined_last']:+.4f} per step"),
            ("real play beats the random policy (by 2 standard errors)",
             entry["real_return"] - random_mean > margin,
             f"{entry['real_return']:.2f} +- {entry['real_return_error']:.2f} vs {random_mean:.2f} +- {random_error:.2f} "
             f"over {entry['eval_episodes']} episodes"),
        ]
        bits = entry.get("bits")
        if bits is not None:               # the two latent checks of v2 5.2
            checks += [
                ("latent bits are used (stuck bits < 0.50)", bits["stuck_bits"] < 0.5, f"{bits['stuck_bits']:.2f}"),
                ("decoder uses the bits (frame error with real bits < 0.95 x random bits)",
                 bits["error_real_bits"] < 0.95 * bits["error_random_bits"],
                 f"{bits['error_real_bits']:.3f} vs {bits['error_random_bits']:.3f}"),
            ]
        print(f"\n===== {self.env_cfg.game}, iteration {entry['iteration']}: promising? =====")
        for label, ok, value in checks:
            print(f"  [{'ok' if ok else '--'}] {label}: {value}")

        if has_rollout:
            at = sorted({1, min(5, self.rollout_len), step, self.rollout_len})
            print(f"  object overlap along imagined rollouts ({rollout['split']} sequences), model / frozen frame: "
                  + ", ".join(f"step {s}: {shown(rollout['overlap'][s - 1])} / {shown(rollout['overlap_frozen'][s - 1])}"
                              for s in at))
            if rollout.get("reward_events") is not None:       # v2's count (4.5.6): events predicted at the very step
                print(f"  rewards and deaths along those rollouts: {rollout['reward_hits']} of {rollout['reward_events']} "
                      f"predicted at the right step, {rollout['false_alarms']} predicted where there was none")
        else:
            print(f"  no real sequence of {self.rollout_len} steps in the buffer yet: episodes are shorter than the rollout")
        on_train = reward_head.get("train") or {}             # absent in reports saved before it was measured
        for name in ("-1", "+1"):
            r, trained = reward_head[name], on_train.get(name)
            print(f"  reward {name} ({reward_head['split']} steps): " + ("no examples" if r is None else
                  f"n = {r['n']}, most likely class right {r['argmax_correct']:.2f}, avg prob {r['mean_prob']:.2f}")
                  + ("" if trained is None else f"; on the steps it trained on: n = {trained['n']}, "
                     f"right {trained['argmax_correct']:.2f}, avg prob {trained['mean_prob']:.2f}"))
        deaths = entry.get("death_stats") or {}
        after_death = deaths.get("reward_after_death_share")
        print(f"  imagined rollouts: {entry['checks']['short_start_share']:.0%} start with fewer than {self.rollout_len} "
              f"real steps left in their episode; {shown(deaths.get('deaths_per_step'), 4)} predicted deaths per agent step; "
              + ("no imagined reward was collected" if after_death is None else
                 f"{after_death:.0%} of the imagined reward was collected after a predicted death"))

        failed = [part for part, ok in (("objects one step ahead", checks[0][1]), ("rollouts against a frozen frame", checks[1][1]),
                                        ("the reward head", checks[2][1]), ("the latent bits", all(ok for _, ok, _ in checks[5:])))
                  if not ok]                                  # the world-model checks that did not pass
        beats_random = checks[4][1]
        if beats_random and not failed:
            print("  -> PROMISING: the policy is already better than random in the real game.")
        elif not failed and checks[3][1]:
            print("  -> MODEL OK, policy not better in the real game yet. Normal for the first 1-2 iterations.")
        elif not failed:
            print("  -> CHECK: the world model passes its checks, but PPO's imagined reward did not go up.")
        else:
            print(f"  -> CHECK the world model: {', '.join(failed)} did not pass."
                  + (" The policy is better than random in the real game all the same." if beats_random else ""))
        times = entry["seconds"]
        print(f"  time: collect {times.get('collect', 0) / 60:.1f} min, model {times.get('model', 0) / 60:.1f} min, "
              f"PPO {times.get('ppo', 0) / 60:.1f} min, checks {times.get('checks', 0) / 60:.1f} min; "
              f"all {self.loop.n_iters} iterations at this pace: about {self.estimated_hours():.1f} h")

# %% markdown
# ## 6. Experiments (new)
# Run in order. Every cell skips or resumes work that is already on Drive.
# ### 6.1 Run store and status

# %% code name=status tags=define
import shutil


def folder_megabytes(folder: str) -> float:
    """Total size of the files under `folder`, in MB."""
    return sum(os.path.getsize(os.path.join(path, name)) for path, _, names in os.walk(folder) for name in names) / 1e6


def print_status(store: RunStore, games):
    """What is already on Drive for these games, and how much room it takes."""
    print(f"runs under {store.base}:")
    for game in games:
        baselines = sorted(glob.glob(f"{store.game_dir(game)}/ppo_baseline/seed*/results.json"))
        print(f"  {game}: {len(baselines)} PPO baseline(s) done")
        for folder in sorted(glob.glob(f"{store.game_dir(game)}/simple_*")):
            progress = load_json(f"{folder}/progress.json")
            where = "not started" if progress is None else f"iteration {progress['iteration']}, phase '{progress['phase']}'"
            print(f"  {game}: {os.path.basename(folder)}: {where}, {folder_megabytes(folder):,.0f} MB")
    # A SimPLe run rewrites its state file (about 500 MB at full width, 125 MB at half width)
    # about 66 times. If Drive keeps the replaced copies in its trash they still count against
    # the quota, so keep an eye on the free space.
    print(f"  everything here: {folder_megabytes(store.base):,.0f} MB; "
          f"free space reported for this drive: {shutil.disk_usage(store.base).free / 1e9:,.1f} GB")

# %% code name=store tags=run
STORE = RunStore(DRIVE_ROOT, smoke=SMOKE_TEST, smoke_tag=SMOKE_TAG)
LOOP = LoopSettings.smoke_test() if SMOKE_TEST else replace(LoopSettings(), eval_episodes=EVAL_EPISODES)
N_FINAL_EPISODES = 4 if SMOKE_TEST else FINAL_EVAL_EPISODES
RUN_PPO_SEEDS = PPO_SEEDS[:1] if SMOKE_TEST else PPO_SEEDS            # as in v2, a smoke test runs one baseline
RUN_SIMPLE_SEEDS = SIMPLE_SEEDS[:1] if SMOKE_TEST else SIMPLE_SEEDS
os.makedirs(STORE.figures_dir, exist_ok=True)
STORE.write_manifest(dict(SMOKE_TEST=SMOKE_TEST, STOP_AFTER_ITERATION=STOP_AFTER_ITERATION, GAMES=GAMES,
                          SIMPLE_SEEDS=SIMPLE_SEEDS, PPO_SEEDS=PPO_SEEDS, MODEL_TYPE=MODEL_TYPE, WIDTH_SCALE=WIDTH_SCALE,
                          STOCH_LATENT_WARMUP=STOCH_LATENT_WARMUP, ROLLOUT_LEN=ROLLOUT_LEN,
                          END_IMAGINED_ON_DEATH=END_IMAGINED_ON_DEATH, EVAL_EPISODES=EVAL_EPISODES,
                          FINAL_EVAL_EPISODES=FINAL_EVAL_EPISODES, ENV_OPTIONS=ENV_OPTIONS))
print_status(STORE, GAMES)

# %% markdown
# ### 6.2 Game survey
# A look at the candidate games before spending hours on one: random play through the training env, a few thousand steps each. The four candidates have a fixed camera that shows the whole level, per-event rewards, and (with our settings) a black background, which is the closest Procgen gets to Pong.
#
# What to read off the table:
# - **episode length**: imagined rollouts are N steps long. If most episodes are shorter than N, most rollouts run past the point where the real episode ended (4.11).
# - **steps with reward** and **how episodes end**: the reward head needs examples of +1 and of -1.
# - **pixels that change**: how much the world model has to redraw each step.

# %% code name=survey tags=define
def survey_game(game: str, n_steps: int, seed: int = 0) -> tuple:
    """Random play for `n_steps` through the training env. Returns (statistics, four frames)."""
    env = make_env(make_env_config(game))
    rng = np.random.default_rng(seed)
    frame, _ = env.reset(seed=seed)
    lengths, returns, endings, changed, objects, frames = [], [], Counter(), [], [], []
    steps, raw_return, rewarded = 0, 0.0, 0
    for t in range(n_steps):
        previous = frame
        frame, _, terminated, truncated, info = env.step(int(rng.integers(env.action_space.n)))
        steps += 1
        raw_return += info["raw_reward"]
        rewarded += info["raw_reward"] != 0
        if terminated or truncated:
            lengths.append(steps)
            returns.append(raw_return)
            endings["completed" if info["level_complete"] else "time limit" if truncated else "failed"] += 1
            steps, raw_return = 0, 0.0
            frame, _ = env.reset()
        else:
            changed.append(float((frame != previous).any(axis=2).mean()))
            objects.append(float((frame.max(axis=2) > FOREGROUND_THRESHOLD).mean()))
        if t % max(n_steps // 4, 1) == n_steps // 8:
            frames.append(frame)
    env.close()
    lengths = np.array(lengths if lengths else [n_steps])       # no episode ended: report the steps played
    return ({"game": game, "steps": n_steps, "episodes": len(returns),
             "length_mean": float(lengths.mean()), "length_median": float(np.median(lengths)),
             "share_10_steps_or_more": float((lengths >= 10).mean()), "share_25_steps_or_more": float((lengths >= 25).mean()),
             "return_mean": float(np.mean(returns)) if returns else None,
             "return_std": float(np.std(returns)) if returns else None,
             "steps_with_reward": rewarded / n_steps, "endings": dict(endings),
             "pixels_changed": float(np.mean(changed)), "object_pixels": float(np.mean(objects))}, frames[:4])

# %% code name=game_survey tags=run
SURVEY_GAMES = ["bigfish", "starpilot", "bossfight", "plunder"]
SURVEY_STEPS = 300 if SMOKE_TEST else 5_000

survey, survey_frames = [], {}
for game in SURVEY_GAMES:
    try:
        stats, survey_frames[game] = survey_game(game, SURVEY_STEPS)
        survey.append(stats)
    except Exception as error:      # a game that cannot be built must not stop the notebook; say so and move on
        print(f"could not survey {game}: {type(error).__name__}: {error}")
save_json(survey, f"{STORE.base}/survey.json")

print(f"random play, {SURVEY_STEPS:,} steps per game")
print(f"{'game':10s} {'episodes':>8s} {'length':>7s} {'median':>7s} {'>=10':>6s} {'>=25':>6s} {'return':>7s} {'+-':>6s} "
      f"{'rewarded':>9s} {'changed':>8s} {'objects':>8s}  how episodes end")
for s in survey:
    shown_return = "   n/a    n/a" if s["return_mean"] is None else f"{s['return_mean']:7.2f} {s['return_std']:6.2f}"
    print(f"{s['game']:10s} {s['episodes']:8d} {s['length_mean']:7.0f} {s['length_median']:7.0f} "
          f"{s['share_10_steps_or_more']:6.0%} {s['share_25_steps_or_more']:6.0%} {shown_return} "
          f"{s['steps_with_reward']:9.2%} {s['pixels_changed']:8.1%} {s['object_pixels']:8.1%}  {s['endings']}")

if survey_frames:
    fig, axes = plt.subplots(len(survey_frames), 4, figsize=(7.2, 1.9 * len(survey_frames)), squeeze=False)
    for row, (game, frames) in enumerate(survey_frames.items()):
        for column in range(4):
            ax = axes[row, column]
            if column < len(frames):
                ax.imshow(frames[column])
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(game)
    fig.suptitle("Candidate games under random play (64x64 frames, as the agent sees them)", fontsize=10)
    plt.tight_layout()
    fig.savefig(f"{STORE.figures_dir}/survey_frames.png", dpi=150)
    plt.show()

# %% markdown
# ### 6.3 PPO baselines
# One run per game and seed (5.2). Minutes each.

# %% code name=run_baselines tags=run
for game in GAMES:
    for seed in RUN_PPO_SEEDS:
        BaselineRun(make_env_config(game), seed, STORE, loop=LOOP).run()

# %% markdown
# ### 6.4 SimPLe
# One run per game and seed (5.3). Hours each: the report after the first iteration gives an estimate for the whole run. With `STOP_AFTER_ITERATION = 1` every run stops after that report.

# %% code name=run_simple tags=run
for game in GAMES:
    for seed in RUN_SIMPLE_SEEDS:
        run = SimPLeRun(make_env_config(game), seed, STORE, model_type=MODEL_TYPE, width_scale=WIDTH_SCALE,
                        rollout_len=ROLLOUT_LEN, end_imagined_on_death=END_IMAGINED_ON_DEATH, loop=LOOP,
                        latent_warmup=STOCH_LATENT_WARMUP if MODEL_TYPE.startswith("stochastic_paper_code") else None)
        run.run(stop_after_iteration=STOP_AFTER_ITERATION)
        del run                                 # frees the model and the buffer before the next run
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# %% markdown
# ### 6.5 Evaluate every saved policy
# Both methods are scored here by the same evaluator (4.9), on the same levels:
# - **learning curves**: every saved policy (PPO: every 6,400 steps; SimPLe: after every iteration) plays `EVAL_EPISODES` levels with policy temperature 1.0. SimPLe's were already scored during its run, and those results are reused.
# - **final scores**: the last policy of every finished run plays `FINAL_EVAL_EPISODES` other levels, at temperature 1.0 and 0.5 (the paper evaluates at 0.5, App D; v2 reports both).
#
# The cell ends by checking, from the recorded level seeds, that no evaluation level was seen in training.

# %% code name=evaluation_pass tags=define
def evaluate_saved_policies(store: RunStore, games, loop: LoopSettings, n_final: int):
    """Fills in every missing evaluation of every saved policy. Finished ones are skipped."""
    for game in games:
        cfg = make_env_config(game)
        store.random_reference(cfg, loop.eval_episodes)
        store.random_reference(cfg, n_final, kind="final", seed=FINAL_EVAL_SEED)

        for results_file in sorted(glob.glob(f"{store.game_dir(game)}/ppo_baseline/seed*/results.json")):
            results, folder = load_json(results_file), os.path.dirname(results_file)
            policies = results["checkpoints"] + [{"real_steps": results["real_steps"], "file": "policy_final.pt"}]
            for policy in policies:
                path = f"{folder}/{policy['file']}"
                describe = dict(method="ppo", game=game, run=f"ppo_baseline_seed{results['seed']}",
                                run_seed=results["seed"], model_type="", width_scale="",
                                real_steps=policy["real_steps"], iteration="")
                evaluate_cached(evaluation_path(path), "curve", cfg, lambda: store.load_policy(path, cfg),
                                loop.eval_episodes, EVAL_SEED, **describe)
                if policy["file"] == "policy_final.pt":
                    for temperature in (1.0, 0.5):
                        evaluate_cached(evaluation_path(path), "final", cfg, lambda: store.load_policy(path, cfg),
                                        n_final, FINAL_EVAL_SEED, temperature, **describe)

        for log_file in sorted(glob.glob(f"{store.game_dir(game)}/simple_*/log.json")):
            log, folder = load_json(log_file), os.path.dirname(log_file)
            settings, iterations = log["settings"], [entry["iteration"] for entry in log["iterations"]]
            if not iterations or max(iterations) < settings["loop"]["n_iters"]:
                print(f"{game}: {os.path.basename(folder)} has finished {len(iterations)} of "
                      f"{settings['loop']['n_iters']} iterations; no final score yet")
                continue
            path = f"{folder}/policy_iter{max(iterations):02d}.pt"
            describe = dict(method="simple", game=game, run=os.path.basename(folder), run_seed=settings["seed"],
                            model_type=settings["model_type"], width_scale=settings["width_scale"],
                            real_steps=max(iterations) * settings["loop"]["steps_per_iter"], iteration=max(iterations))
            for temperature in (1.0, 0.5):
                evaluate_cached(evaluation_path(path), "final", cfg, lambda: store.load_policy(path, cfg),
                                n_final, FINAL_EVAL_SEED, temperature, **describe)


def check_evaluation_levels_are_unseen(store: RunStore, games):
    """Compares the level seeds recorded during training with those the evaluations played."""
    for game in games:
        trained = set()
        for path in glob.glob(f"{store.game_dir(game)}/simple_*/levels_iter*.json"):
            trained.update(load_json(path))
        for path in glob.glob(f"{store.game_dir(game)}/ppo_baseline/seed*/results.json"):
            trained.update(load_json(path)["level_seeds"])
        evaluated = set()
        for path in glob.glob(f"{store.game_dir(game)}/**/*.eval.json", recursive=True):
            for entry in load_json(path)["evaluations"].values():
                evaluated.update(entry["level_seeds"])
        shared = trained & evaluated
        print(f"{game}: {len(trained):,} training levels, {len(evaluated):,} evaluation levels, {len(shared)} in both")
        if make_env_config(game).num_levels == 0:       # with a fixed level set, training and evaluation share it by design
            assert not shared, f"{game}: evaluation levels {sorted(shared)[:5]} were also used in training"

# %% code name=evaluate_policies tags=run
evaluate_saved_policies(STORE, GAMES, LOOP, N_FINAL_EPISODES)
check_evaluation_levels_are_unseen(STORE, GAMES)
print_status(STORE, GAMES)

# %% markdown
# ## 7. Results (new)
# ### 7.1 The run dataset
# Everything the runs measured is gathered from the run folders into three plain files under `simple_runs_procgen/dataset`:
# - `episodes.csv`: one row per evaluation episode: game, method, run, real steps, level, raw score, training-reward score, length, solved.
# - `model_quality.csv`: one row per SimPLe iteration: the world-model checks of 4.10, the reward head, the imagined reward, the death statistics of 4.11 and the time each phase took.
# - `runs.json`: one record per run: its settings, how far it got, where it is saved.
#
# The figures and the table below are drawn from these files only, so they can be redrawn later without rerunning anything.

# %% code name=run_dataset tags=define
import csv

EPISODE_COLUMNS = ["game", "method", "run", "model_type", "width_scale", "run_seed", "real_steps", "iteration", "kind",
                   "temperature", "episode", "level_seed", "raw_return", "training_return", "length", "solved"]


def write_csv(path: str, columns: list, rows: list):
    """Writes rows (dicts) to a CSV file through a temp file, like v2's save helpers (4.6)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(path + ".tmp", path)


def read_csv(path: str) -> list:
    """Reads a CSV file back as a list of dicts, turning numbers into numbers and empty cells into None."""
    def parse(text):
        if text == "":
            return None
        try:
            number = float(text)
            return int(number) if number.is_integer() and "." not in text and "e" not in text.lower() else number
        except ValueError:
            return text

    with open(path, newline="") as f:
        return [{key: parse(value) for key, value in row.items()} for row in csv.DictReader(f)]


class RunDataset:
    """Builds the run dataset (7.1) from what the runs saved. It only reads JSON files, and
    rebuilding it gives the same files, so it can be run at any time, also while runs are unfinished."""

    def __init__(self, store: RunStore, games):
        self.store, self.games = store, games

    def episode_rows(self) -> list:
        """One row per evaluation episode, from every <policy>.eval.json."""
        rows = []
        for game in self.games:
            for path in sorted(glob.glob(f"{self.store.game_dir(game)}/**/*.eval.json", recursive=True)):
                saved = load_json(path)
                for key in sorted(saved["evaluations"]):
                    entry = saved["evaluations"][key]
                    for episode in range(entry["n_episodes"]):
                        rows.append({**{column: saved.get(column, "") for column in EPISODE_COLUMNS[:8]},
                                     "kind": entry["kind"], "temperature": entry["temperature"], "episode": episode,
                                     "level_seed": entry["level_seeds"][episode], "raw_return": entry["returns"][episode],
                                     "training_return": entry["training_returns"][episode],
                                     "length": entry["lengths"][episode], "solved": entry["solved"][episode]})
        return rows

    def quality_rows(self) -> list:
        """One row per SimPLe iteration, from every run's log.json."""
        rows = []
        for game in self.games:
            for log_file in sorted(glob.glob(f"{self.store.game_dir(game)}/simple_*/log.json")):
                log = load_json(log_file)
                settings = log["settings"]
                for entry in log["iterations"]:
                    checks, n = entry["checks"], entry["rollout_len"]
                    rollout, head = checks["rollout"], checks["reward_head"]
                    deaths, seconds, bits = entry.get("death_stats") or {}, entry["seconds"], entry.get("bits") or {}

                    def at(name, step):
                        return rollout[name][step - 1] if rollout["split"] is not None else None

                    row = {"game": game, "run": os.path.basename(os.path.dirname(log_file)),
                           "model_type": settings["model_type"], "width_scale": settings["width_scale"],
                           "run_seed": settings["seed"], "iteration": entry["iteration"], "real_steps": entry["real_steps"],
                           "rollout_len": n, "real_return": entry["real_return"], "real_return_error": entry["real_return_error"],
                           "edge_score": checks["one_step"]["edge_score"], "one_step_split": checks["one_step"]["split"],
                           "rollout_split": rollout["split"], "reward_split": head["split"],
                           "imagined_first": entry["imagined_first"], "imagined_last": entry["imagined_last"],
                           "deaths_per_step": deaths.get("deaths_per_step"),
                           "reward_after_death_share": deaths.get("reward_after_death_share"),
                           "short_start_share": checks["short_start_share"], "entropy": entry["entropy"]}
                    for step, label in ((1, "1"), (min(5, n), "5"), (min(10, n), "10"), (n, "N")):
                        for name in ("overlap", "overlap_frozen", "pixel_error", "moving_pixel_error"):
                            row[f"{name}_step{label}"] = at(name, step)
                    on_train = head.get("train") or {}        # absent in reports saved before it was measured
                    for name, label in (("-1", "minus"), ("0", "zero"), ("+1", "plus")):
                        group, trained = head[name] or {}, on_train.get(name) or {}
                        row.update({f"reward_{label}_n": group.get("n", 0), f"reward_{label}_correct": group.get("argmax_correct"),
                                    f"reward_{label}_prob": group.get("mean_prob"),
                                    f"reward_{label}_train_n": trained.get("n"), f"reward_{label}_train_correct":
                                    trained.get("argmax_correct"), f"reward_{label}_train_prob": trained.get("mean_prob")})
                    row.update({f"rollout_{name}": rollout.get(name) for name in ("reward_events", "reward_hits", "false_alarms")})
                    row.update({f"seconds_{phase}": seconds.get(phase) for phase in ("collect", "model", "ppo", "checks")})
                    row.update({name: bits.get(name) for name in ("stuck_bits", "error_real_bits", "error_lstm_bits", "error_random_bits")})
                    rows.append(row)
        return rows

    def run_records(self) -> list:
        """One record per run: what it was, how far it got, where it is."""
        records = []
        for game in self.games:
            for results_file in sorted(glob.glob(f"{self.store.game_dir(game)}/ppo_baseline/seed*/results.json")):
                results = load_json(results_file)
                records.append({"game": game, "method": "ppo", "run": f"ppo_baseline_seed{results['seed']}",
                                "seed": results["seed"], "finished": True, "real_steps": results["real_steps"],
                                "seconds": results["seconds"], "settings": results["ppo_cfg"],
                                "folder": os.path.dirname(results_file)})
            for settings_file in sorted(glob.glob(f"{self.store.game_dir(game)}/simple_*/settings.json")):
                folder = os.path.dirname(settings_file)
                settings, log = load_json(settings_file), load_json(f"{folder}/log.json", {"iterations": []})
                done = [entry["iteration"] for entry in log["iterations"]]
                records.append({"game": game, "method": "simple", "run": os.path.basename(folder), "seed": settings["seed"],
                                "finished": bool(done) and max(done) >= settings["loop"]["n_iters"],
                                "iterations_done": max(done) if done else 0,
                                "real_steps": (max(done) if done else 0) * settings["loop"]["steps_per_iter"],
                                "seconds": sum(sum(v for v in entry["seconds"].values() if v) for entry in log["iterations"]),
                                "settings": settings, "notebook_builds": log.get("notebook_builds", []), "folder": folder})
        return records

    def build(self) -> dict:
        """Writes the three files and returns their contents."""
        episodes, quality, runs = self.episode_rows(), self.quality_rows(), self.run_records()
        write_csv(f"{self.store.dataset_dir}/episodes.csv", EPISODE_COLUMNS, episodes)
        write_csv(f"{self.store.dataset_dir}/model_quality.csv", list(quality[0]) if quality else ["game"], quality)
        save_json(runs, f"{self.store.dataset_dir}/runs.json")
        print(f"run dataset in {self.store.dataset_dir}: {len(episodes):,} evaluation episodes, "
              f"{len(quality)} SimPLe iterations, {len(runs)} runs")
        return {"episodes": episodes, "model_quality": quality, "runs": runs}

# %% code name=build_dataset tags=run
RunDataset(STORE, GAMES).build()

# %% markdown
# ### 7.2 Figures
# Saved to `simple_runs_procgen/figures`:
# - **learning_curves.png**: game score against real steps for both methods, one line per run, with the random policy for reference. The shaded band is one standard error over the evaluation episodes.
# - **final_scores.png**: the final policies on `FINAL_EVAL_EPISODES` fresh levels, with 95% intervals. Under each panel is the difference SimPLe - PPO, measured level by level.
# - **model_quality.png**: the world-model checks of 4.10 per iteration, one row of panels per game. The overlap panels also show the frozen start frame, which the model has to beat.
# - **rollout_frames_&lt;game&gt;.png**: real frames above the world model's imagined ones, from the same start and actions.
#
# PPO is always blue and SimPLe always orange, and the world model's lines are orange because it is SimPLe's. The pair was checked to stay distinguishable under the common forms of colour blindness, and the lines are also named in text. Each legend sits above its panels, where it cannot cover data. With several games the panels wrap into rows, so a figure stays narrow enough to read.

# %% code name=figures tags=define
FIGURE_COLORS = {"ppo": "#257de0", "simple": "#f47230", "random": "#8a8a8a", "frozen": "#8a8a8a"}
FIGURE_LABELS = {"ppo": "PPO (model-free)", "simple": "SimPLe", "random": "random policy"}
INK, INK_SOFT, GRID_LINE, AXIS_LINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"     # text, axis text, grid, axes
LINE_STYLE = dict(linewidth=2, solid_capstyle="round", solid_joinstyle="round",
                  marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5)
REFERENCE_WIDTH = 1.2                         # what a method is compared with (random policy, frozen frame): a thinner grey line
TITLE_INCHES, LEGEND_INCHES = 0.42, 0.20      # room kept above the panels for a figure's title and for its legend row


def panel_grid(n_rows: int, n_columns: int, panel_width: float, panel_height: float, legend: bool = False) -> tuple:
    """A figure of equal panels, with room above them for the title and, if `legend`, the
    legend row that finish_figure adds. Returns (figure, 2-D array of axes)."""
    header = TITLE_INCHES + (LEGEND_INCHES if legend else 0)
    return plt.subplots(n_rows, n_columns, figsize=(panel_width * n_columns, panel_height * n_rows + header), squeeze=False)


def game_panels(games, per_row: int, panel_width: float, panel_height: float, legend: bool = False) -> tuple:
    """One panel per game, at most `per_row` beside each other, so that a figure of many games
    stays narrow enough to read on a page. Returns (figure, one axes per game)."""
    n_rows = -(-len(games) // per_row)
    n_columns = -(-len(games) // n_rows)          # rows as even as possible: 4 games at 3 per row give 2 + 2, not 3 + 1
    fig, axes = panel_grid(n_rows, n_columns, panel_width, panel_height, legend)
    for unused in axes.flat[len(games):]:
        unused.set_visible(False)
    return fig, list(axes.flat[:len(games)])


def finish_figure(fig, title: str, path: str, legend_axes=None):
    """Puts the title at the top left and, if `legend_axes` is given, one legend for those
    panels in a row under it. The legend is kept outside the panels because inside one it
    can land on the data. Then fits the panels into the rest, saves the figure and shows it."""
    height, header = fig.get_figheight(), TITLE_INCHES
    fig.text(0.01, 1 - 0.12 / height, title, ha="left", va="top", fontsize=11, color=INK)
    if legend_axes is not None:
        entries = {}                              # label -> line: each label once, however many lines carry it
        for ax in legend_axes:
            for line, label in zip(*ax.get_legend_handles_labels()):
                entries.setdefault(label, line)
        if entries:
            fig.legend(list(entries.values()), list(entries), loc="upper left", bbox_to_anchor=(0.01, 1 - TITLE_INCHES / height),
                       ncols=len(entries), frameon=False, fontsize=8.5, labelcolor=INK_SOFT, borderaxespad=0, borderpad=0)
        header += LEGEND_INCHES
    fig.tight_layout(rect=(0, 0, 1, 1 - header / height))
    fig.savefig(path, dpi=150)
    plt.show()


def style_axes(ax, title: str, xlabel: str, ylabel: str):
    """Quiet axes: thin solid grid lines, no box, grey axis text. The data is the loud part."""
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=INK_SOFT)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_SOFT)
    ax.grid(True, axis="y", color=GRID_LINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_LINE)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)


def step_ticks(ax, max_steps: float):
    """Round tick positions for an axis of real steps, written 0 / 20K / 40K once it reaches 10,000."""
    magnitude = 10 ** np.floor(np.log10(max(max_steps, 600) / 6))       # the power of ten below a sixth of the axis
    step = next(m * magnitude for m in (1, 2, 5, 10) if max_steps <= 6 * m * magnitude)     # 1, 2 or 5 times it: at most 6 steps
    ticks = np.arange(0, max_steps + step / 2, step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(t) // 1000}K" if max_steps >= 10_000 and t > 0 else f"{int(t):,}" for t in ticks])


def curve_points(rows: list) -> tuple:
    """rows of one run -> (real steps, mean return, standard error), sorted by real steps."""
    steps = sorted({row["real_steps"] for row in rows})
    stats = [mean_and_error([row["raw_return"] for row in rows if row["real_steps"] == s]) for s in steps]
    return np.array(steps), np.array([m for m, _ in stats]), np.nan_to_num(np.array([e for _, e in stats]))


def bootstrap_interval(values, n_resamples: int = 2_000, seed: int = 0) -> tuple:
    """95% interval for the mean of `values`, by resampling them with replacement."""
    values = np.asarray(values, dtype=np.float64)
    picks = np.random.default_rng(seed).integers(len(values), size=(n_resamples, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def final_returns(episodes: list, game: str, method: str, temperature: float = 1.0) -> dict:
    """Final-score episodes of one method on one game: {level seed: mean raw return over its runs}."""
    by_level = {}
    for row in episodes:
        if (row["game"], row["method"], row["kind"], row["temperature"]) == (game, method, "final", temperature):
            by_level.setdefault(row["level_seed"], []).append(row["raw_return"])
    return {level: float(np.mean(values)) for level, values in by_level.items()}


def paired_difference(episodes: list, game: str, temperature: float = 1.0):
    """SimPLe minus PPO on the final-score levels, compared level by level (both played the same
    levels). Returns (mean difference, low, high, number of levels), or None if either is missing."""
    ppo, simple = final_returns(episodes, game, "ppo", temperature), final_returns(episodes, game, "simple", temperature)
    levels = sorted(set(ppo) & set(simple))
    if not levels:
        return None
    differences = [simple[level] - ppo[level] for level in levels]
    low, high = bootstrap_interval(differences)
    return float(np.mean(differences)), low, high, len(levels)


def label_line_ends(ax, ends: dict):
    """Names each method beside the last point of its line; `ends` maps a method to that point
    (x, y). Where the two names would be printed over each other the panel gets neither, and
    the legend above the panels names the lines. Moving the names apart instead would leave
    them beside the wrong points. Each name has a white backing, so that it stays readable
    where another line passes behind it."""
    (x_low, x_high), (y_low, y_high) = ax.get_xlim(), ax.get_ylim()
    if len(ends) == 2:              # the names collide if the two points are close both ways; a name is about 9 points tall
        (x_a, y_a), (x_b, y_b) = ends.values()
        if abs(x_a - x_b) < 0.15 * (x_high - x_low) and abs(y_a - y_b) < 0.08 * (y_high - y_low):
            return
    for method, point in ends.items():
        ax.annotate(FIGURE_LABELS[method].split(" ")[0], point, xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))


def plot_learning_curves(episodes: list, games, path: str):
    """Game score against real steps: one panel per game, one line per run."""
    fig, axes = game_panels(games, per_row=2, panel_width=5.6, panel_height=3.5, legend=True)
    for ax, game in zip(axes, games):
        rows = [r for r in episodes if r["game"] == game and r["kind"] == "curve" and r["temperature"] == 1.0]
        max_steps = max([r["real_steps"] for r in rows] + [1])
        random_returns = [r["raw_return"] for r in rows if r["method"] == "random"]
        if random_returns:
            ax.axhline(float(np.mean(random_returns)), color=FIGURE_COLORS["random"], linewidth=REFERENCE_WIDTH,
                       label=FIGURE_LABELS["random"])
        ends = {}
        for method in ("ppo", "simple"):
            for run in sorted({r["run"] for r in rows if r["method"] == method}):
                steps, mean, error = curve_points([r for r in rows if r["run"] == run])
                ax.fill_between(steps, mean - error, mean + error, color=FIGURE_COLORS[method], alpha=0.10, linewidth=0)
                ax.plot(steps, mean, color=FIGURE_COLORS[method], label=FIGURE_LABELS[method], **LINE_STYLE)
                if method not in ends or steps[-1] > ends[method][0]:       # the run that got furthest carries the name
                    ends[method] = (steps[-1], mean[-1])
        style_axes(ax, game, "real agent steps", "game score per episode")
        step_ticks(ax, max_steps)
        ax.set_xlim(0, max_steps * 1.12)        # room for the names at the line ends
        label_line_ends(ax, ends)
    finish_figure(fig, "SimPLe and model-free PPO on Procgen, same number of real steps", path, legend_axes=axes)


def plot_final_scores(episodes: list, games, path: str):
    """Final policies on fresh levels: mean and 95% interval per method, one panel per game,
    and under each panel the difference SimPLe - PPO measured level by level."""
    methods = ("random", "ppo", "simple")
    fig, axes = game_panels(games, per_row=3, panel_width=3.9, panel_height=3.7)
    for ax, game in zip(axes, games):
        for position, method in enumerate(methods):
            values = list(final_returns(episodes, game, method).values())
            if not values:
                continue
            mean, (low, high) = float(np.mean(values)), bootstrap_interval(values)
            ax.plot([position, position], [low, high], color=FIGURE_COLORS[method], linewidth=2, solid_capstyle="round")
            ax.plot([position], [mean], color=FIGURE_COLORS[method], linestyle="none", marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{mean:.2f}", (position, mean), xytext=(10, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK)
        difference = paired_difference(episodes, game)
        note = ("no finished SimPLe run yet" if difference is None else
                f"SimPLe - PPO: {difference[0]:+.2f}\n(95% interval {difference[1]:+.2f} to {difference[2]:+.2f})")
        # The x axis needs no name, because its ticks name the methods. The comparison goes in its place.
        style_axes(ax, game, note, "game score per episode")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(["random", "PPO", "SimPLe"])
        ax.set_xlim(-0.6, len(methods) - 0.3)
    finish_figure(fig, "Final policies: mean score and 95% interval", path)


def plot_model_quality(quality: list, games, path: str):
    """World-model checks per iteration (4.10): one row of panels per game, one line per run."""
    lengths = sorted({r["rollout_len"] for r in quality})
    last_step = f"imagined step {lengths[0]}" if len(lengths) == 1 else "the last imagined step"
    panels = [("edge_score", None, "edge score, one step ahead"),
              ("overlap_step10", "overlap_frozen_step10", "object overlap at imagined step 10"),
              ("overlap_stepN", "overlap_frozen_stepN", f"object overlap at {last_step}")]
    if lengths[-1] <= 10:           # rollouts no longer than 10 steps: "step 10" already is the last step
        del panels[1]
    last_iteration = max(r["iteration"] for r in quality)
    fig, axes = panel_grid(len(games), len(panels), panel_width=4.3, panel_height=3.0, legend=True)
    for row, game in enumerate(games):
        rows = [r for r in quality if r["game"] == game]
        for ax, (model_column, frozen_column, title) in zip(axes[row], panels):
            for run in sorted({r["run"] for r in rows}):
                points = sorted((r for r in rows if r["run"] == run), key=lambda r: r["iteration"])
                frozen = [(r["iteration"], r[frozen_column]) for r in points if frozen_column and r[frozen_column] is not None]
                model = [(r["iteration"], r[model_column]) for r in points if r[model_column] is not None]
                if model:
                    ax.plot(*zip(*model), color=FIGURE_COLORS["simple"], label="world model", **LINE_STYLE)
                if frozen:          # drawn under the model's line: zorder below the default of 2
                    ax.plot(*zip(*frozen), color=FIGURE_COLORS["frozen"], label="frozen start frame", zorder=1.9,
                            linewidth=REFERENCE_WIDTH, marker="o", markersize=3.5)
            style_axes(ax, title, "iteration", "")
            ax.set_ylim(-0.03, 1.05)            # a little below 0, so that a line at 0 is not hidden by the axis
            ax.set_xlim(0.5, last_iteration + 0.5)
            ax.set_xticks(range(1, last_iteration + 1, -(-last_iteration // 8)))     # whole iterations, about 8 ticks at most
        axes[row, 0].set_ylabel(game, fontsize=10, color=INK)                        # the row's name
    finish_figure(fig, "World model: are the objects where they should be? (1 = perfect)", path, legend_axes=axes.flat)


def plot_rollout_frames(store: RunStore, run_record: dict, path: str, seed: int = 7):
    """Real frames above the frames the run's world model imagines from the same start and
    actions (the figure of v2 7.1). Loads the run's newest model and buffer from Drive."""
    settings, folder = run_record["settings"], run_record["folder"]
    progress = load_json(f"{folder}/progress.json")
    if progress is None or not progress["buffer_file"] or not os.path.exists(f"{folder}/state.pt"):
        print(f"{run_record['run']}: no trained world model saved yet")
        return
    cfg, loop, n = make_env_config(settings["game"]), settings["loop"], settings["rollout_len"]
    env = make_env(cfg, stack=True)
    buffer = ReplayBuffer.load(f"{folder}/{progress['buffer_file']}",
                               make_data_config(loop["steps_per_iter"], loop["n_iters"], folder, settings["seed"]), cfg)
    model = build_world_model(settings["model_type"], env, settings["width_scale"]).to(DEVICE)
    model.load_state_dict(torch.load(f"{folder}/state.pt", map_location=DEVICE, weights_only=False)["world_model"])
    split, data = RolloutDiagnostics(buffer, 1, n, seed=seed)._first_split_that_works(
        lambda s: buffer.sample_sequences(1, n, np.random.default_rng(seed), split=s))
    if data is None:
        print(f"{run_record['run']}: no real sequence of {n} steps to show")
        return
    start_stack, actions, real_frames, _ = data
    step_fn, stack, imagined = make_step_fn(model), torch.from_numpy(start_stack).to(DEVICE), []
    for t in range(n):
        frame, _ = step_fn(stack, torch.from_numpy(actions[:, t]).to(DEVICE))
        stack = torch.cat([stack[:, 1:], frame[:, None]], dim=1)
        imagined.append(frame[0].cpu().numpy())
    shown = sorted({1, min(5, n), min(10, n), n})
    fig, axes = panel_grid(2, len(shown), panel_width=2.1, panel_height=2.1)
    for column, step in enumerate(shown):
        for row, (label, frames) in enumerate((("real", real_frames[0]), ("imagined", imagined))):
            ax = axes[row, column]
            ax.imshow(np.asarray(frames[step - 1]).transpose(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"step {step}", fontsize=9, color=INK)
            if column == 0:
                ax.set_ylabel(label, fontsize=9, color=INK_SOFT)
    finish_figure(fig, f"{settings['game']}: a real sequence ({split}) and the model's rollout from its start", path)

# %% code name=draw_figures tags=run
episodes = read_csv(f"{STORE.dataset_dir}/episodes.csv")
model_quality = read_csv(f"{STORE.dataset_dir}/model_quality.csv")
run_records = load_json(f"{STORE.dataset_dir}/runs.json")

plot_learning_curves(episodes, GAMES, f"{STORE.figures_dir}/learning_curves.png")
plot_final_scores(episodes, GAMES, f"{STORE.figures_dir}/final_scores.png")
if model_quality:
    plot_model_quality(model_quality, GAMES, f"{STORE.figures_dir}/model_quality.png")
for game in GAMES:
    simple_runs = [record for record in run_records if record["game"] == game and record["method"] == "simple"]
    if simple_runs:
        plot_rollout_frames(STORE, simple_runs[0], f"{STORE.figures_dir}/rollout_frames_{game}.png")
print("figures saved to", STORE.figures_dir)

# %% markdown
# ### 7.3 Results table
# Final scores per game, also saved as `figures/results_table.md`. Scores are the raw game score per episode. The last column is the Procgen paper's normalized return, (score - R_min) / (R_max - R_min), with its constants for the difficulty in use (App C).

# %% code name=results_table tags=define
# R_min and R_max per game from the Procgen paper, App C. R_min is the score of a policy that
# cannot see the screen, R_max the best achievable (or an estimate of it).
PROCGEN_SCORE_RANGE = {
    "easy": {"coinrun": (5, 10), "starpilot": (2.5, 64), "caveflyer": (3.5, 12), "dodgeball": (1.5, 19),
             "fruitbot": (-1.5, 32.4), "chaser": (0.5, 13), "miner": (1.5, 13), "jumper": (3, 10), "leaper": (3, 10),
             "maze": (5, 10), "bigfish": (1, 40), "heist": (3.5, 10), "climber": (2, 12.6), "plunder": (4.5, 30),
             "ninja": (3.5, 10), "bossfight": (0.5, 13)},
    "hard": {"coinrun": (5, 10), "starpilot": (1.5, 35), "caveflyer": (2, 13.4), "dodgeball": (1.5, 19),
             "fruitbot": (-0.5, 27.2), "chaser": (0.5, 14.2), "miner": (1.5, 20), "jumper": (1, 10), "leaper": (1.5, 10),
             "maze": (4, 10), "bigfish": (0, 40), "heist": (2, 10), "climber": (1, 12.6), "plunder": (3, 30),
             "ninja": (2, 10), "bossfight": (0.5, 13)},
}


def results_table(episodes: list, run_records: list, games) -> str:
    """The final scores as a Markdown table."""
    def cell(values):
        if not values:
            return "no finished run"
        mean, error = mean_and_error(values)
        return f"{mean:.2f} +- {error:.2f}" if len(values) > 1 else f"{mean:.2f}"

    lines = ["| Game | Method | Runs | Real steps | Score, T = 1.0 | Score, T = 0.5 | Normalized, T = 1.0 |",
             "|---|---|---|---|---|---|---|"]
    for game in games:
        score_range = PROCGEN_SCORE_RANGE.get(make_env_config(game).distribution_mode, {}).get(game)
        for method, label in (("random", "random policy"), ("ppo", "PPO (model-free)"), ("simple", "SimPLe")):
            records = [r for r in run_records if r["game"] == game and r["method"] == method and r["finished"]]
            t1 = list(final_returns(episodes, game, method, 1.0).values())
            t05 = list(final_returns(episodes, game, method, 0.5).values())
            steps = "0" if method == "random" else ", ".join(sorted({f"{r['real_steps']:,}" for r in records})) or "-"
            normalized = "-"
            if t1 and score_range:
                normalized = f"{(float(np.mean(t1)) - score_range[0]) / (score_range[1] - score_range[0]):.3f}"
            lines.append(f"| {game} | {label} | {'-' if method == 'random' else len(records)} | {steps} | {cell(t1)} "
                         f"| {'-' if method == 'random' else cell(t05)} | {normalized} |")
        difference = paired_difference(episodes, game)
        if difference is not None:
            lines.append(f"| {game} | SimPLe - PPO, level by level | | | {difference[0]:+.2f} (95% interval "
                         f"{difference[1]:+.2f} to {difference[2]:+.2f}, {difference[3]} levels) | | |")
    lines += ["", "Scores are mean +- standard error over the evaluation levels (averaged over runs first). "
              "For reference, Pong in v2 (7.2), 96,000 real steps: PPO -20.4, SimPLe deterministic 9.1 +- 6.4, "
              "SimPLe stochastic 10.0 +- 3.8 (10 episodes each, score range -21 to +21)."]
    return "\n".join(lines)

# %% code name=print_results_table tags=run
table = results_table(episodes, run_records, GAMES)
with open(f"{STORE.figures_dir}/results_table.md", "w") as f:
    f.write(table + "\n")
print(table)

# %% markdown
# ## 8. Our picks and limitations
# **Our picks (not in the SimPLe paper, or different from v2):**
# - **-1 for failing** (1.3). The paper adds no such reward. Without it, dying costs nothing inside the world model. An episode cut off by the game's step limit is not counted as a failure.
# - **Reward clipping** to {-1, 0, +1} for training, as in v2. In Procgen this makes a +10 level-completion bonus count the same as a +1 pickup. Scores are always the raw game score.
# - **Game settings**: easy mode, the full level distribution, black backgrounds, one look per object type (0.1). The first two follow the Procgen paper (Sec 2.1, 2.2). The last two make frames closer to Pong's and are easier for the world model than the default look of the games.
# - **Evaluation** on levels never used in training, 64 episodes per curve point and 200 per final score, the same levels for both methods (4.9).
# - **Rollout length N = 25**, as in our final Pong runs; the paper's main runs use 50.
# - **Imagined episodes never end** by default, as in the paper. `END_IMAGINED_ON_DEATH` (4.11) is our addition and is off unless stated.
# - **World-model checks** (4.10) are ours, and they have pass marks in the per-iteration report (5.3). The edge-score mark of 0.50 is ours. It separates two things we measured: predictors that draw nothing, repeat the last frame or smear the objects score 0 (4.12), and the first bigfish pilot (full width, N = 25, seed 0) scored 0.77 after one iteration. The reward mark of 0.20 is the one v2 used for Pong's points, and is a judgement. A head that knows nothing gives a reward or a death about its base rate, which is under 0.01 in bigfish, and the same pilot scored 0.00 on held-out steps.
# - Everything already marked **our pick** in v2.
#
# **Limitations:**
# - **The comparison is at one budget and with our PPO.** The baseline is v2's Atari-configured PPO (5.2), not the Procgen paper's, and both methods train on our changed reward. The numbers say how the two compare here; they are not comparable with published Procgen results.
# - **A death is treated differently in the real game and in the model** (4.11). In the real game it ends the episode; in the world model it costs 1 and play goes on. The per-iteration report says how much imagined reward is collected after a predicted death.
# - **30% of the world model's weights do not train at 64x64** (4.8), because we kept the layers of App C.
# - **Few seeds.** As in v2, a SimPLe run takes hours, so there is one per game unless `SIMPLE_SEEDS` says otherwise. The intervals in Section 7 cover evaluation noise, not the difference between training runs.
# - **Deaths are rare training examples.** A death is always the last step of an episode, and v2's 2-frame training sampler (4.5.4) draws last steps half as often as others. The reward-head row for -1 in each report shows whether deaths are being predicted.
# - **The checks in 4.10 assume a black background** (`use_backgrounds=False`).
