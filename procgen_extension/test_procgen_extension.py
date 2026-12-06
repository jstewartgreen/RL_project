"""Unit tests for the Procgen extension.

The tests execute the notebook's own cells (built in memory from cells.py and the team
notebook) against the fake Procgen engine and the gymnasium / matplotlib stand-ins in
testing_stubs.py, so they need only torch and numpy. They say nothing about the real
Procgen library: the notebook's check cells (1.5 and 4.12) do that when it runs on Colab.
Those check cells are also run here, against the fake.

One class, TestFiguresWithMatplotlib, draws the figures with the real matplotlib. It is
skipped where matplotlib is not installed.

Several tests come in pairs: one shows that the code passes, the other breaks the code on
purpose and shows that the same check then fails. A check that cannot fail proves nothing.

Usage (from the repo root):
    .venv/bin/python procgen_extension/test_procgen_extension.py -v           # everything, a few minutes on a CPU
    .venv/bin/python procgen_extension/test_procgen_extension.py TestResume   # one class
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_notebook                                                                  # noqa: E402
import testing_stubs                                                                   # noqa: E402
from testing_stubs import FakeGame, FakeProcgenGym3Env, install_stubs, load_cells, run_cell, run_cells   # noqa: E402

# ---------------------------------------------------------------------------------------
# Set-up: run the notebook's definitions once, in a scratch folder
# ---------------------------------------------------------------------------------------
START_DIR = os.getcwd()
WORKDIR = tempfile.mkdtemp(prefix="procgen_tests_")
os.chdir(WORKDIR)                       # the notebook saves under ./simple_runs_procgen_local when not on Colab
HAVE_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None     # asked before the stand-in takes its place
install_stubs()
NOTEBOOK = build_notebook.build(write=False, verbose=False)
CELLS = load_cells(NOTEBOOK)
NS = {"__name__": "__main__"}           # the namespace the notebook's cells run in
NOTEBOOK_CHECKS = []                    # the unittest classes of the notebook's check cells

with contextlib.redirect_stdout(io.StringIO()):
    _rows = run_cells(CELLS, NS, tags=["define", "install"], verbose=False)     # with the stand-in in place, the install cell only defines
assert all(row[3] == "ran" for row in _rows), f"a define cell failed: {_rows[-1]}"
NS["run_checks"] = lambda *cases: NOTEBOOK_CHECKS.extend(cases)     # collect the check classes instead of running them now
_rows = run_cells(CELLS, NS, tags=["check"], verbose=False)
assert all(row[3] == "ran" for row in _rows), f"a check cell failed: {_rows[-1]}"

NARROW = 1 / 12                         # width scale for fast tests: 96 -> 8, 768 -> 64
NOOP = 4


def tearDownModule():
    os.chdir(START_DIR)
    shutil.rmtree(WORKDIR, ignore_errors=True)


def load_tests(loader, standard_tests, pattern):
    """Adds the notebook's own check classes to this module's tests."""
    suite = unittest.TestSuite()
    suite.addTests(standard_tests)
    for case in NOTEBOOK_CHECKS:
        suite.addTests(loader.loadTestsFromTestCase(case))
    return suite


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def quiet(function, *args, **kwargs):
    """Calls a function with its printing swallowed (the runs print a page per iteration)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def game_config(**changes):
    return replace(NS["make_env_config"]("bigfish"), **changes)


def smoke_store(tag):
    return NS["RunStore"](os.path.join(WORKDIR, "runs"), smoke=True, smoke_tag=tag)


def passes(case, method):
    """Runs one test method of a notebook check class and says whether it passed."""
    result = unittest.TestResult()
    case(method).run(result)
    return result.wasSuccessful()


def same_tensors(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def with_one_line_changed(cell_id, old, new):
    """A copy of the notebook's namespace in which one cell was re-run with one piece of its
    code replaced: a deliberately broken version of whatever that cell defines."""
    source = next(cell["source"] for cell in CELLS if cell["id"] == cell_id)
    assert source.count(old) == 1, f"{old!r} should appear exactly once in cell {cell_id}"
    broken = dict(NS)
    exec(compile(source.replace(old, new), f"<broken {cell_id}>", "exec"), broken)
    return broken


def saved_weights(path, key):
    return torch.load(path, map_location="cpu", weights_only=False)[key]


def new_simple_run(store, cls=None, **settings):
    """A SimPLeRun with the smoke loop and the narrow model, for seed 0 on bigfish."""
    settings = {"width_scale": NARROW, "rollout_len": 10, **settings}
    return quiet(cls or NS["SimPLeRun"], game_config(), 0, store, **settings)


_EXPERIMENT = {}


def experiment():
    """One finished smoke experiment (a PPO baseline, a SimPLe run, all evaluations), made once
    and shared by the tests that only read it."""
    if not _EXPERIMENT:
        store, loop = smoke_store("experiment"), NS["LoopSettings"].smoke_test()
        quiet(NS["BaselineRun"](game_config(), 0, store, loop=loop).run)
        run = new_simple_run(store)
        quiet(run.run)
        quiet(NS["evaluate_saved_policies"], store, ["bigfish"], loop, 4)
        _EXPERIMENT.update(store=store, loop=loop, simple_dir=run.run_dir,
                           baseline_dir=store.baseline_dir("bigfish", 0))
    return _EXPERIMENT


def playing_env(seed=3, **config_changes):
    """A training env after reset, with its fake game exposed so a test can arrange a situation."""
    env = NS["make_env"](game_config(**config_changes))
    env.reset(seed=seed)
    game = env.unwrapped._engine._games[0]
    game.enemies = []                                   # nothing happens unless the test places it
    game.foods = [np.array([2.0, 2.0])]                 # far from the agent, which starts in the middle
    return env, game


# ---------------------------------------------------------------------------------------
# The build and the test harness
# ---------------------------------------------------------------------------------------
class TestBuild(unittest.TestCase):
    """build_notebook.py: team cells are copied exactly, and the saved notebook is current."""

    def setUp(self):
        with open(build_notebook.TEAM_NOTEBOOK) as f:
            self.team = {cell["id"]: "".join(cell["source"]) for cell in json.load(f)["cells"]}
        self.built = {cell["id"]: cell for cell in NOTEBOOK["cells"]}

    def test_team_cells_are_byte_identical_to_v2(self):
        copied = [cell for cell in NOTEBOOK["cells"] if "team" in cell["metadata"].get("tags", [])]
        self.assertEqual(len(copied), 21)
        for cell in copied:
            self.assertEqual("".join(cell["source"]), self.team[cell["id"]], f"team cell {cell['id']} was altered")

    def test_the_one_patched_cell_differs_in_one_line(self):
        patched = [cell for cell in NOTEBOOK["cells"] if "team-patched" in cell["metadata"].get("tags", [])]
        self.assertEqual([cell["id"] for cell in patched], ["b276ec79"])
        ours, theirs = "".join(patched[0]["source"]).split("\n"), self.team["b276ec79"].split("\n")
        different = [(a, b) for a, b in zip(ours, theirs) if a != b]
        self.assertEqual(len(ours), len(theirs))
        self.assertEqual(different, [("    env = SimPLeProcgenEnv(cfg)", "    env = SimPLeEnv(cfg)")])

    def test_code_cells_are_plain_python_with_known_tags(self):
        for cell in CELLS:
            self.assertTrue(set(cell["tags"]) <= {"define", "check", "run", "install", "team", "team-patched"})
            for line in cell["source"].split("\n"):
                self.assertFalse(line.lstrip().startswith(("!", "%")),
                                 f"cell {cell['id']} has a notebook magic, which the dry run would not execute")

    def test_notebook_file_is_up_to_date(self):
        with open(build_notebook.OUTPUT) as f:
            on_disk = json.load(f)
        self.assertEqual(on_disk, NOTEBOOK, "SimPLe_Procgen.ipynb is stale: run build_notebook.py")

    def test_build_stamp_is_filled_in(self):
        self.assertRegex(NS["NOTEBOOK_BUILD"], r"^[0-9a-f]{16}$")
        self.assertRegex(NS["TEAM_NOTEBOOK_SHA256"], r"^[0-9a-f]{16}$")

    def test_harness_catches_an_annotation_that_colab_would_reject(self):
        # Python 3.13 (Colab) evaluates annotations when a function is defined; 3.14 (local) does not.
        namespace = {"__name__": "__main__"}
        good = {"index": 0, "id": "good", "tags": [], "source": "def f(x: int) -> int:\n    return x\n"}
        bad = {"index": 1, "id": "bad", "tags": [], "source": "def g(x: NotDefinedAnywhere):\n    return x\n"}
        run_cell(good, namespace)
        with self.assertRaises(NameError):
            run_cell(bad, namespace)


class TestFakeEngine(unittest.TestCase):
    """The stand-in behaves the way the Procgen sources say the real engine does."""

    def make(self, num=1, **options):
        return FakeProcgenGym3Env(num=num, env_name="bigfish", distribution_mode="easy", **options)

    def test_first_observation(self):
        reward, observation, first = self.make(rand_seed=1).observe()
        self.assertEqual((observation["rgb"].shape, observation["rgb"].dtype), ((1, 64, 64, 3), np.uint8))
        self.assertTrue(first[0])
        self.assertEqual(reward[0], 0.0)

    def test_episode_end_shows_the_next_level_with_the_last_reward(self):
        env = self.make(rand_seed=2)
        game = env._games[0]
        level = int(env.get_info()[0]["level_seed"])
        game.enemies = [{"position": game.agent.copy(), "speed": 0.0}]      # the agent is touching an enemy
        game.foods[0] = game.agent.copy()                                   # ... and a food
        env.act(np.array([NOOP]))
        reward, _, first = env.observe()
        info = env.get_info()[0]
        self.assertTrue(first[0])
        self.assertEqual(reward[0], 1.0)                                    # the finished episode's last reward
        self.assertEqual((int(info["prev_level_seed"]), int(info["prev_level_complete"])), (level, 0))
        self.assertNotEqual(int(info["level_seed"]), level)                 # the engine has already moved on

    def test_level_seeds_depend_only_on_the_seed_and_the_env_index(self):
        one, three = self.make(1, rand_seed=7), self.make(3, rand_seed=7)
        self.assertEqual(int(one.get_info()[0]["level_seed"]), int(three.get_info()[0]["level_seed"]))
        self.assertEqual(len({int(info["level_seed"]) for info in three.get_info()}), 3)

    def test_strictness(self):
        with self.assertRaises(AssertionError):
            self.make(rand_seed=np.int64(3))            # gym3 accepts only plain Python ints
        with self.assertRaises(AssertionError):
            self.make(rand_seed=1).act([NOOP])          # the real act() calls .astype on its argument
        with self.assertRaises(TypeError):
            self.make(rand_seed=1, seed=3)              # not an option of ProcgenGym3Env
        env = self.make(rand_seed=1)
        env.close()
        with self.assertRaises(AssertionError):
            env.observe()


# ---------------------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------------------
class TestEnvSituations(unittest.TestCase):
    """SimPLeProcgenEnv in situations that random play rarely produces, arranged in the fake game."""

    def test_reward_and_death_on_the_same_step_give_minus_one(self):
        env, game = playing_env()
        game.foods[0] = game.agent.copy()
        game.enemies = [{"position": game.agent.copy(), "speed": 0.0}]
        _, reward, terminated, truncated, info = env.step(NOOP)
        self.assertEqual((reward, terminated, truncated), (-1.0, True, False))
        self.assertEqual((info["raw_reward"], info["level_complete"]), (1.0, False))

    def test_completing_the_level_is_not_penalised(self):
        env, game = playing_env()
        game.foods[0] = game.agent.copy()
        game.foods_eaten = FakeGame.FOOD_TO_WIN - 1
        _, reward, terminated, truncated, info = env.step(NOOP)
        self.assertEqual((reward, terminated, truncated), (1.0, True, False))      # 1 + 10 raw, clipped to +1
        self.assertEqual((info["raw_reward"], info["level_complete"]), (11.0, True))

    def test_the_step_limit_is_a_truncation_without_penalty(self):
        env, game = playing_env()
        game.cur_time = game.timeout - 1
        env.unwrapped._steps = env.unwrapped.time_limit - 1
        _, reward, terminated, truncated, info = env.step(NOOP)
        self.assertEqual((reward, terminated, truncated), (0.0, False, True))

    def test_penalty_and_clipping_can_be_switched_off(self):
        env, game = playing_env(death_penalty=False)
        game.enemies = [{"position": game.agent.copy(), "speed": 0.0}]
        self.assertEqual(env.step(NOOP)[1], 0.0)
        env, game = playing_env(clip_rewards=False)
        game.foods[0] = game.agent.copy()
        game.foods_eaten = FakeGame.FOOD_TO_WIN - 1
        self.assertEqual(env.step(NOOP)[1], 11.0)

    def test_reset_in_the_middle_of_an_episode_starts_another_level(self):
        env, _ = playing_env()
        env.step(NOOP)
        _, info = env.reset()
        self.assertEqual(len(env.unwrapped.level_seeds), 2)
        self.assertEqual(info["level_seed"], env.unwrapped.level_seeds[-1])
        self.assertNotEqual(*env.unwrapped.level_seeds)

    def test_returned_frames_are_not_overwritten_by_later_steps(self):
        # The fake hands out its internal frame buffer; an env that forgot to copy would fail here.
        env = NS["make_env"](game_config())
        first, _ = env.reset(seed=5)
        kept = first.copy()
        rng = np.random.default_rng(0)
        for _ in range(30):
            _, _, terminated, truncated, _ = env.step(int(rng.integers(15)))
            if terminated or truncated:
                env.reset()
        self.assertTrue((first == kept).all())

    def test_spaces_exist_before_the_first_reset(self):
        env = NS["make_env"](game_config(), stack=True)       # FrameStack reads the space in its constructor
        self.assertEqual(env.observation_space.shape, (4, 3, 64, 64))
        self.assertIsNone(env.unwrapped._engine)


class TestChecksCatchBrokenEnvs(unittest.TestCase):
    """The notebook's env checks (1.5) pass on SimPLeProcgenEnv and fail on broken versions of it."""

    def setUp(self):
        self.correct = NS["SimPLeProcgenEnv"]
        self.addCleanup(NS.__setitem__, "SimPLeProcgenEnv", self.correct)
        self.checks = next(case for case in NOTEBOOK_CHECKS if case.__name__ == "TestProcgenEnv")

    def test_checks_pass_on_the_real_class(self):
        for method in unittest.defaultTestLoader.getTestCaseNames(self.checks):
            self.assertTrue(passes(self.checks, method), method)

    def test_env_that_shows_the_next_level_at_an_episode_end_is_caught(self):
        correct = self.correct

        class ShowsNextLevel(correct):
            def step(self, action):
                frame, reward, terminated, truncated, info = super().step(action)
                return (self._frame.copy() if terminated or truncated else frame), reward, terminated, truncated, info

        NS["SimPLeProcgenEnv"] = ShowsNextLevel
        self.assertFalse(passes(self.checks, "test_episode_end_repeats_the_last_frame_then_reset_gives_the_next_level"))

    def test_env_that_ignores_the_seed_is_caught(self):
        correct = self.correct

        class IgnoresSeed(correct):
            def reset(self, *, seed=None, options=None):
                return super().reset(seed=None if seed is None else 0)

        NS["SimPLeProcgenEnv"] = IgnoresSeed
        self.assertFalse(passes(self.checks, "test_seed_decides_the_level"))
        pipeline = next(case for case in NOTEBOOK_CHECKS if case.__name__ == "TestPipelineOnProcgen")
        self.assertFalse(passes(pipeline, "test_vectorised_envs_play_different_levels"))

    def test_env_without_the_failure_penalty_is_caught(self):
        correct = self.correct

        class NoPenalty(correct):
            def step(self, action):
                frame, reward, terminated, truncated, info = super().step(action)
                return frame, float(np.sign(info["raw_reward"])), terminated, truncated, info

        NS["SimPLeProcgenEnv"] = NoPenalty
        self.assertFalse(passes(self.checks, "test_training_reward_and_raw_reward"))


# ---------------------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------------------
class TestEvaluatorCounting(unittest.TestCase):
    """ProcgenEvaluator counts exactly one episode per copy, including its last reward."""

    def first_episodes_by_hand(self, seed, n):
        """Each copy's first episode under NOOP, stepped directly on the engine."""
        engine = NS["make_procgen"](game_config(), num=n, rand_seed=seed)
        playing, lengths, returns = np.ones(n, bool), np.zeros(n, int), np.zeros(n)
        while playing.any():
            engine.act(np.full(n, NOOP))
            reward, _, first = engine.observe()
            lengths[playing] += 1
            returns[playing] += np.array(reward)[playing]
            playing &= ~np.array(first)
        return lengths.tolist(), returns.tolist()

    def test_matches_an_independent_count(self):
        result = NS["ProcgenEvaluator"](game_config(), n_episodes=6, seed=77).run(NS["ScriptedAgent"]([]))
        lengths, returns = self.first_episodes_by_hand(seed=77, n=6)
        self.assertEqual(result["lengths"], lengths)
        self.assertEqual(result["returns"], returns)
        self.assertGreater(len(set(lengths)), 1, "the copies should not all end together")

    def test_the_completion_bonus_on_the_last_step_is_counted(self):
        # With one food to win, random play often completes a level: the +10 arrives on the step that ends it.
        with mock.patch.object(FakeGame, "FOOD_TO_WIN", 1):
            result = NS["ProcgenEvaluator"](game_config(), n_episodes=16, seed=5).run(None)
        solved = [i for i, s in enumerate(result["solved"]) if s]
        self.assertTrue(solved, "expected at least one completed level")
        for i in solved:
            self.assertEqual(result["returns"][i], 11.0)                    # 1 for the food + 10 bonus
            self.assertEqual(result["training_returns"][i], 1.0)            # clipped, and no penalty
        failed = [i for i, s in enumerate(result["solved"]) if not s]
        self.assertTrue(all(result["training_returns"][i] == -1.0 for i in failed))

    def test_an_evaluator_that_keeps_counting_finished_copies_is_caught(self):
        broken = with_one_line_changed("pg-evaluator", "lengths[playing] += 1", "lengths += 1")
        result = broken["ProcgenEvaluator"](game_config(), n_episodes=6, seed=77).run(NS["ScriptedAgent"]([]))
        lengths, _ = self.first_episodes_by_hand(seed=77, n=6)
        self.assertNotEqual(result["lengths"], lengths)                     # the comparison of the test above fails

    def test_an_evaluator_that_drops_the_last_reward_is_caught(self):
        broken = with_one_line_changed("pg-evaluator", "returns[playing] += reward[playing]",
                                       "returns[playing & ~ended] += reward[playing & ~ended]")
        with mock.patch.object(FakeGame, "FOOD_TO_WIN", 1):
            result = broken["ProcgenEvaluator"](game_config(), n_episodes=16, seed=5).run(None)
        solved = [i for i, s in enumerate(result["solved"]) if s]
        self.assertTrue(solved)
        self.assertTrue(all(result["returns"][i] == 0.0 for i in solved))   # the 11 points of the last step are gone

    def test_gym_registry_stand_in(self):
        # .venv has no `gym`, which is the case the stand-in is for: Procgen's import must still work.
        self.addCleanup(lambda: [sys.modules.pop(name, None) for name in ("gym", "gym.envs", "gym.envs.registration")])
        self.assertNotIn("gym", sys.modules)
        quiet(NS["ensure_gym_registry"])
        from gym.envs.registration import register
        self.assertIsNone(register(id="procgen-bigfish-v0", entry_point="procgen.gym_registration:make_env",
                                   kwargs={"env_name": "bigfish"}))

    def test_procgen_is_fetched_only_where_its_wheel_can_work(self):
        needs = NS["needs_procgen_install"]
        self.assertTrue(needs(True, "Linux", "x86_64", False))       # Colab: always, as in every run so far
        self.assertTrue(needs(True, "Linux", "x86_64", True))
        self.assertTrue(needs(False, "Linux", "x86_64", False))      # another Linux machine without Procgen
        self.assertFalse(needs(False, "Linux", "x86_64", True))      # ... and one that has it is left alone
        self.assertFalse(needs(False, "Darwin", "arm64", False))     # the wheel's library cannot load on a Mac,
        self.assertFalse(needs(False, "Darwin", "x86_64", False))    # whichever processor the Mac has,
        self.assertFalse(needs(False, "Linux", "aarch64", False))    # on another kind of processor,
        self.assertFalse(needs(False, "Windows", "AMD64", False))    # or on Windows

    def test_the_install_cell_downloads_nothing_in_a_test_run(self):
        # With the stand-in in place Procgen counts as present, so neither these tests nor a dry run
        # would fetch the real library, on this Mac or on a Linux machine.
        self.assertTrue(NS["procgen_importable"]())
        self.assertFalse(NS["needs_procgen_install"](False, "Linux", "x86_64", NS["procgen_importable"]()))
        self.assertNotIn(NS["PROCGEN_DIR"], sys.path)

    def test_cached_evaluations_are_not_repeated(self):
        path = os.path.join(WORKDIR, "cache_test.eval.json")
        calls = []

        def get_agent():
            calls.append(1)
            return None

        first = NS["evaluate_cached"](path, "curve", game_config(), get_agent, 3, 11, method="random")
        again = NS["evaluate_cached"](path, "curve", game_config(), get_agent, 3, 11, method="random")
        more = NS["evaluate_cached"](path, "curve", game_config(), get_agent, 5, 11, method="random")
        self.assertEqual(first, again)
        self.assertEqual((len(calls), more["n_episodes"]), (2, 5))          # the second call was served from the file


# ---------------------------------------------------------------------------------------
# The imagined env
# ---------------------------------------------------------------------------------------
class TestTerminatingImaginedEnv(unittest.TestCase):
    """With the option off it is v2's TrackedImaginedEnv; with it on, predicted deaths end episodes."""

    def setUp(self):
        cfg = game_config()
        env = NS["make_env"](cfg, stack=True)
        self.buffer = NS["ReplayBuffer"].from_env(env, NS["make_data_config"](200, 1, "unused", 0), cfg)
        NS["collect"](env, NS["random_policy_fn"](15, 0), 200, self.buffer, seed=3)

        def step_fn(stack, action):         # "the game": frames stay as they are, action 0 dies, action 1 scores
            reward = torch.where(action == 0, -1.0, torch.where(action == 1, 1.0, 0.0))
            return stack[:, -1], reward
        self.step_fn = step_fn

    def play(self, env, script):
        outputs = [env.reset().clone()]
        for actions in script:
            stack, reward, done = env.step(np.array(actions))
            outputs.append((stack.clone(), reward.clone(), np.array(done)))
        return outputs

    def test_off_is_identical_to_the_team_env(self):
        script = [[1, 0, 2, 2], [1, 1, 0, 2], [2, 1, 1, 1]]
        ours = NS["TerminatingImaginedEnv"](self.step_fn, self.buffer, n_envs=4, seed=9, device="cpu")
        theirs = NS["TrackedImaginedEnv"](self.step_fn, self.buffer, n_envs=4, seed=9, device="cpu")
        a, b = self.play(ours, script), self.play(theirs, script)
        self.assertTrue(torch.equal(a[0], b[0]))
        for (stack_a, reward_a, done_a), (stack_b, reward_b, done_b) in zip(a[1:], b[1:]):
            self.assertTrue(torch.equal(stack_a, stack_b) and torch.equal(reward_a, reward_b))
            self.assertFalse(done_a.any() or done_b.any())
        self.assertEqual(ours.rng.bit_generator.state, theirs.rng.bit_generator.state)      # same random numbers used
        self.assertEqual(ours.take_mean(), theirs.take_mean())

    def test_death_statistics(self):
        env = NS["TerminatingImaginedEnv"](self.step_fn, self.buffer, n_envs=4, seed=9, device="cpu")
        self.play(env, [[1, 0, 2, 2], [1, 1, 0, 2], [2, 1, 1, 1]])
        stats = env.death_stats()
        self.assertEqual(stats["deaths_per_step"], 2 / 12)
        # positive reward: 1 + 2 + 3 = 6 in all; after a death: agent 1 scores twice, agent 2 once
        self.assertEqual(stats["reward_after_death_share"], 3 / 6)
        self.assertEqual(env.death_stats(), {"deaths_per_step": 0.0, "reward_after_death_share": None})

    def test_on_ends_the_episode_and_restarts_from_a_real_state(self):
        env = NS["TerminatingImaginedEnv"](self.step_fn, self.buffer, n_envs=4, seed=9, end_on_death=True, device="cpu")
        start = env.reset().clone()
        stack, reward, done = env.step(np.array([1, 0, 2, 2]))
        carried_on = torch.cat([start[:, 1:], start[:, -1:]], dim=1)        # the stack one step later, in this "game"
        self.assertEqual(done.tolist(), [False, True, False, False])
        self.assertTrue(torch.equal(stack[[0, 2, 3]], carried_on[[0, 2, 3]]))   # the survivors carry on
        self.assertFalse(torch.equal(stack[1], carried_on[1]))              # the dead agent got a new start state
        self.assertEqual(reward.tolist(), [1.0, -1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------------------
# The world model
# ---------------------------------------------------------------------------------------
def action_blind_model(model_type, env, width_scale=1.0):
    """A deliberately broken world model: every action has the same embedding, and it cannot learn otherwise."""
    model = NS["build_world_model"](model_type, env, width_scale)
    with torch.no_grad():
        model.action_embedding.weight.copy_(model.action_embedding.weight[:1].expand_as(model.action_embedding.weight))
    model.action_embedding.weight.requires_grad_(False)
    return model


class TestWorldModelChecksCatchABrokenModel(unittest.TestCase):
    """The overfitting check of 4.12 cannot be passed by a model that ignores the action."""

    def setUp(self):
        torch.manual_seed(0)
        self.env = NS["make_env"](game_config(), stack=True)

    def test_action_blind_model_predicts_the_same_frame_for_every_action(self):
        # The batch pairs each stack with all 15 actions and 15 different targets (checked in the
        # notebook by test_overfitting_batch_needs_the_action). A model that predicts the same frame
        # for all of them can be right for at most one, so it cannot memorise the batch.
        stack, action, next_frame, _ = NS["moving_square_batch"](NS["build_world_model"]("deterministic", self.env, NARROW).cfg)
        for build, should_differ in ((NS["build_world_model"], True), (action_blind_model, False)):
            model = build("deterministic", self.env, NARROW).eval()
            with torch.no_grad():
                frames = model(stack[:15], action[:15])[0].argmax(dim=1)     # the 15 actions on one stack
            self.assertEqual(len({frame.numpy().tobytes() for frame in frames}) > 1, should_differ)
        self.assertEqual(len({frame.numpy().tobytes() for frame in next_frame[:15]}), 15)

    @unittest.skipUnless(os.environ.get("SLOW_TESTS"), "about 4 minutes on a CPU; set SLOW_TESTS=1 to run it")
    def test_the_notebook_overfitting_check_fails_on_the_action_blind_model(self):
        checks = next(case for case in NOTEBOOK_CHECKS if case.__name__ == "TestWorldModelAt64")
        with mock.patch.dict(NS, {"build_world_model": action_blind_model}):
            self.assertFalse(quiet(passes, checks, "test_overfits_a_moving_square"))
        self.assertTrue(quiet(passes, checks, "test_overfits_a_moving_square"))

class TestModelWidths(unittest.TestCase):
    """The world model at full and half width, at Procgen's frame size (the numbers quoted in the notebook)."""

    def setUp(self):
        torch.manual_seed(0)
        self.env = NS["make_env"](game_config(), stack=True)

    def test_full_and_half_width_run_forward_and_backward(self):
        sizes = {}
        for scale in (1.0, 0.5):
            model = NS["build_world_model"]("deterministic", self.env, scale)
            frame_logits, reward_logits = model(torch.rand(2, 4, 3, 64, 64), torch.tensor([0, 14]))
            self.assertEqual((tuple(frame_logits.shape), tuple(reward_logits.shape)), ((2, 256, 3, 64, 64), (2, 3)))
            (frame_logits.mean() + reward_logits.mean()).backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            sizes[scale] = sum(p.numel() for p in model.parameters())
        self.assertEqual(sizes[1.0], 82_137_635)        # 82.1M with 15 actions, as the notebook says
        self.assertAlmostEqual(sizes[0.5] / 1e6, 20.6, delta=0.1)

    def test_about_24_million_weights_never_train_at_full_width(self):
        model = NS["build_world_model"]("deterministic", self.env, 1.0)
        untrained, total = NS["count_untrained_weights"](model)
        self.assertAlmostEqual(untrained / 1e6, 24.0, delta=1.0)            # "24M of the 82M" in 4.8
        # The same model on Pong-sized frames has a 2x2 bottleneck and almost none:
        pong = NS["WorldModel"](NS["WorldModelConfig"](n_actions=15))
        untrained_pong, _ = NS["count_untrained_weights"](pong)
        self.assertLess(untrained_pong / total, 0.02)


# ---------------------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------------------
V2_CELLS_FOR_RUN_SIMPLE = ["b276ec79", "f00c303e", "fa79a4dc", "3ff99547", "9b6572a0", "9f275d17", "d09338ae",
                           "b9e8f91d", "f6c58edf", "0072d7c7", "10b1bd2b", "64bb6595", "4df1bf13", "0bea1a8c",
                           "a0322d2d", "92bdd21c", "f19bfd9e", "a19bad05", "392442b8", "9bbf71de", "9ed0a475",
                           "33eada43", "328f6fab", "4d0ee533", "8579297a", "15f094e1"]


def v2_namespace(narrow=True):
    """A second namespace holding v2's own code, run_simple included, on the Procgen stand-in:
    this notebook's section 0 and 1 cells, then v2's cells taken straight from the team notebook.
    With narrow=False v2's make_world_model is left as it is (the full-width model)."""
    with open(build_notebook.TEAM_NOTEBOOK) as f:
        team = {cell["id"]: "".join(cell["source"]) for cell in json.load(f)["cells"]}
    namespace = {"__name__": "__main__"}
    ours = {cell["id"]: cell for cell in CELLS}
    for cell_id in ("pg-settings", "pg-drive", "pg-imports", "pg-env-config", "pg-procgen-env"):
        run_cell(ours[cell_id], namespace)
    for index, cell_id in enumerate(V2_CELLS_FOR_RUN_SIMPLE):
        source = team[cell_id].replace("env = SimPLeEnv(cfg)", "env = SimPLeProcgenEnv(cfg)")
        run_cell({"index": index, "id": cell_id, "tags": [], "source": source}, namespace)
    if narrow:      # the same narrow model as the tests give SimPLeRun, built from v2's own classes
        namespace["make_world_model"] = lambda model_type, env: namespace["WorldModel"](
            namespace["WorldModelConfig"].from_env(env, **NS["scaled_widths"](NARROW)))
    return namespace


class TestFidelityToV2(unittest.TestCase):
    """SimPLeRun runs the same algorithm as v2's run_simple: same seed, same policy, bit for bit."""

    @classmethod
    def setUpClass(cls):
        v2 = quiet(v2_namespace)
        v2_dir = quiet(v2["run_simple"], "deterministic", "paper_code", 10, seed=0, smoke=True)
        cls.v2_policy = saved_weights(f"{v2_dir}/policy_iter01.pt", "agent")
        cls.v2_dir = v2_dir

    def test_policy_after_iteration_one_is_identical(self):
        ours = saved_weights(f"{experiment()['simple_dir']}/policy_iter01.pt", "agent")
        self.assertTrue(same_tensors(ours, self.v2_policy),
                        "SimPLeRun and v2's run_simple gave different policies after iteration 1")

    def test_the_comparison_notices_one_stray_random_draw(self):
        run = new_simple_run(smoke_store("stray_draw"))
        torch.rand(1)                                   # as if something had used the training random stream
        quiet(run.run)
        ours = saved_weights(f"{run.run_dir}/policy_iter01.pt", "agent")
        self.assertFalse(same_tensors(ours, self.v2_policy))

    @unittest.skipUnless(os.environ.get("SLOW_TESTS"), "about 5 minutes on a CPU; set SLOW_TESTS=1 to run it")
    def test_policy_after_iteration_one_is_identical_at_full_width(self):
        # The same comparison with nothing substituted: v2's own make_world_model against WIDTH_SCALE = 1.0.
        v2 = quiet(v2_namespace, narrow=False)
        with mock.patch.dict(v2, {"DRIVE_ROOT": os.path.join(WORKDIR, "v2_full_width")}):
            v2_dir = quiet(v2["run_simple"], "deterministic", "paper_code", 10, seed=0, smoke=True)
        run = new_simple_run(smoke_store("full_width"), width_scale=1.0)
        quiet(run.run)
        self.assertTrue(same_tensors(saved_weights(f"{run.run_dir}/policy_iter01.pt", "agent"),
                                     saved_weights(f"{v2_dir}/policy_iter01.pt", "agent")))

    def test_the_two_runs_differ_after_iteration_one_as_documented(self):
        # v2 evaluates with torch's global generator, so its second iteration starts from another random state.
        ours = saved_weights(f"{experiment()['simple_dir']}/policy_iter02.pt", "agent")
        theirs = saved_weights(f"{self.v2_dir}/policy_iter02.pt", "agent")
        self.assertFalse(same_tensors(ours, theirs))


class Interrupted(Exception):
    pass


def interrupting_run(store, stop_at_save, **settings):
    """A SimPLeRun that stops dead right after its `stop_at_save`-th save, like a lost connection.
    It also keeps a copy of every progress file, for the torn-save test."""
    base = NS["SimPLeRun"]

    class InterruptingRun(base):
        def _after_save(self):
            counter = self.progress["save_counter"]
            shutil.copy(self.progress_path, f"{self.run_dir}/progress_{counter:02d}.pt")
            if counter == stop_at_save:
                raise Interrupted

        def _save_progress(self, **changes):
            super()._save_progress(**changes)
            self._after_save()

        def _save_state(self, **changes):
            super()._save_state(**changes)
            self._after_save()

    return new_simple_run(store, cls=InterruptingRun, **settings)


def run_with_an_interruption_after_every_save(store):
    """Runs to the end, losing the connection after every single save. Returns (run, saves made)."""
    stop_at = 1
    while True:
        run = interrupting_run(store, stop_at)
        try:
            quiet(run.run)
            return run, stop_at - 1
        except Interrupted:
            stop_at += 1


class TestResume(unittest.TestCase):
    """An interrupted and resumed run ends exactly where an uninterrupted one does."""

    def assert_same_end(self, run_dir, same=True):
        reference = experiment()["simple_dir"]
        for key in ("world_model", "agent"):
            equal = same_tensors(saved_weights(f"{run_dir}/state.pt", key), saved_weights(f"{reference}/state.pt", key))
            self.assertEqual(equal, same, f"{key} weights {'differ' if same else 'are the same'}")

    def test_interrupted_after_every_save(self):
        run, saves = run_with_an_interruption_after_every_save(smoke_store("interrupted"))
        self.assertEqual(saves, 13)                     # 7 saves in iteration 1 (two model chunks), 6 in iteration 2
        self.assert_same_end(run.run_dir)
        with open(f"{run.run_dir}/log.json") as f:
            log = json.load(f)
        with open(f"{experiment()['simple_dir']}/log.json") as f:
            reference = json.load(f)
        self.assertEqual([e["iteration"] for e in log["iterations"]], [1, 2])
        self.assertEqual([e["real_return"] for e in log["iterations"]], [e["real_return"] for e in reference["iterations"]])

    def test_a_resume_that_loses_the_random_state_is_noticed(self):
        with mock.patch.object(torch, "set_rng_state", lambda state: None):
            run, _ = run_with_an_interruption_after_every_save(smoke_store("no_rng_restore"))
        self.assert_same_end(run.run_dir, same=False)

    def test_save_torn_between_weights_and_progress(self):
        # v2's failure case: the weights of the PPO phase are on disk, the progress file still says
        # "model trained". Here the progress saved with the weights wins, and nothing is redone.
        store = smoke_store("torn_save")
        run = interrupting_run(store, stop_at_save=6)   # save 6 is the one after iteration 1's PPO phase
        with self.assertRaises(Interrupted):
            quiet(run.run)
        self.assertEqual(run.progress["phase"], "ppo_trained")
        shutil.copy(f"{run.run_dir}/progress_05.pt", run.progress_path)        # as if the second write never happened
        resumed = new_simple_run(store)
        self.assertEqual(resumed.progress["phase"], "ppo_trained")
        quiet(resumed.run)
        self.assert_same_end(resumed.run_dir)

    def test_a_run_folder_refuses_other_settings(self):
        store = smoke_store("settings_check")
        run = new_simple_run(store)
        quiet(run.collect_phase, 1)
        with self.assertRaises(ValueError):
            new_simple_run(store, train_settings_name="v1")
        with self.assertRaises(ValueError):
            quiet(NS["SimPLeRun"], game_config(num_levels=5), 0, store, width_scale=NARROW, rollout_len=10)
        new_simple_run(store, loop=replace(NS["LoopSettings"].smoke_test(), eval_episodes=9))   # not part of the run's identity

    def test_stop_after_iteration_is_ignored_in_smoke_runs_and_honoured_otherwise(self):
        loop = replace(NS["LoopSettings"].smoke_test(), smoke=False)        # the tiny loop, but as a "real" run
        store = NS["RunStore"](os.path.join(WORKDIR, "runs", "pilot"), smoke=False)
        run = quiet(NS["SimPLeRun"], game_config(), 0, store, width_scale=NARROW, rollout_len=10, loop=loop)
        quiet(run.run, stop_after_iteration=1)
        self.assertEqual((run.progress["iteration"], run.progress["phase"]), (1, "done"))
        quiet(run.run)
        self.assertEqual((run.progress["iteration"], run.progress["phase"]), (2, "done"))


class TestBaselineRun(unittest.TestCase):
    def test_saves_policies_along_the_way_and_skips_when_done(self):
        folder = experiment()["baseline_dir"]
        with open(f"{folder}/results.json") as f:
            results = json.load(f)
        self.assertEqual(results["real_steps"], 1_024)
        self.assertEqual(results["checkpoints"], [{"real_steps": 512, "file": "policy_step0000512.pt"}])
        self.assertEqual(sorted(f for f in os.listdir(folder) if f.endswith(".pt")),
                         ["policy_final.pt", "policy_step0000512.pt"])
        self.assertGreaterEqual(len(results["level_seeds"]), 4)
        again = NS["BaselineRun"](game_config(), 0, experiment()["store"], loop=experiment()["loop"])
        self.assertTrue(again.done)
        before = os.path.getmtime(f"{folder}/results.json")
        quiet(again.run)
        self.assertEqual(os.path.getmtime(f"{folder}/results.json"), before)

    def test_real_run_uses_the_simple_budget_and_saves_every_iteration(self):
        store = NS["RunStore"](os.path.join(WORKDIR, "runs", "real"), smoke=False)
        run = NS["BaselineRun"](game_config(), 3, store)
        self.assertEqual((run.budget, run.save_every), (96_000, 6_400))
        self.assertEqual((run.ppo_cfg.n_envs, run.ppo_cfg.n_steps, run.ppo_cfg.seed), (8, 128, 3))

    def test_policy_files_remember_their_game(self):
        store, folder = experiment()["store"], experiment()["baseline_dir"]
        store.load_policy(f"{folder}/policy_final.pt", game_config())
        with self.assertRaises(AssertionError):
            store.load_policy(f"{folder}/policy_final.pt", game_config(game="starpilot"))


class TestOtherConfigurations(unittest.TestCase):
    """Settings the default smoke run does not use."""

    def test_stochastic_model(self):
        run = new_simple_run(smoke_store("stochastic"), model_type="stochastic_paper_code_spatial", latent_warmup=10_000)
        quiet(run.run)
        with open(f"{run.run_dir}/log.json") as f:
            log = json.load(f)
        self.assertEqual(len(log["iterations"]), 2)
        self.assertIn("stuck_bits", log["iterations"][-1]["bits"])           # the team's latent check ran
        self.assertIn("warmup10k", run.run_dir)
        self.assertEqual(run.world_model.cfg.latent_rnn_warmup_steps, 10)   # a smoke run shrinks the warmup, as in v2

    def test_ending_imagined_episodes_on_death(self):
        store = smoke_store("end_on_death")
        run = new_simple_run(store, end_imagined_on_death=True)
        quiet(run.run)
        self.assertIn("endondeath", run.run_dir)
        self.assertEqual((run.progress["iteration"], run.progress["phase"]), (2, "done"))
        with self.assertRaises(AssertionError):                             # -1 must mean failure and nothing else
            new_simple_run(store, end_imagined_on_death=True, reward_mode="expected")
        with self.assertRaises(AssertionError):                             # fruitbot has a negative reward of its own
            quiet(NS["SimPLeRun"], game_config(game="fruitbot"), 0, store, width_scale=NARROW, end_imagined_on_death=True)

    def test_two_games_and_two_seeds(self):
        store, games = smoke_store("two_games"), ["bigfish", "starpilot"]
        loop = replace(NS["LoopSettings"].smoke_test(), n_iters=1)
        for game in games:
            cfg = NS["make_env_config"](game)
            for seed in (0, 1):
                quiet(NS["BaselineRun"](cfg, seed, store, loop=loop).run)
                quiet(quiet(NS["SimPLeRun"], cfg, seed, store, width_scale=NARROW, rollout_len=10, loop=loop).run)
        quiet(NS["evaluate_saved_policies"], store, games, loop, 4)
        quiet(NS["check_evaluation_levels_are_unseen"], store, games)
        data = quiet(NS["RunDataset"](store, games).build)
        self.assertEqual(len(data["runs"]), 8)
        self.assertEqual({(r["game"], r["method"]) for r in data["episodes"]},
                         {(game, method) for game in games for method in ("random", "ppo", "simple")})
        for game in games:                              # the two seeds of a method are separate runs with their own folders
            self.assertEqual(len({r["run"] for r in data["episodes"] if (r["game"], r["method"]) == (game, "simple")}), 2)
            self.assertEqual(len({r["run"] for r in data["episodes"] if (r["game"], r["method"]) == (game, "ppo")}), 2)
            self.assertIsNotNone(NS["paired_difference"](data["episodes"], game))
        episodes = NS["read_csv"](f"{store.dataset_dir}/episodes.csv")
        quality = NS["read_csv"](f"{store.dataset_dir}/model_quality.csv")
        os.makedirs(store.figures_dir, exist_ok=True)
        quiet(NS["plot_learning_curves"], episodes, games, f"{store.figures_dir}/learning_curves.png")
        quiet(NS["plot_final_scores"], episodes, games, f"{store.figures_dir}/final_scores.png")
        quiet(NS["plot_model_quality"], quality, games, f"{store.figures_dir}/model_quality.png")
        table = NS["results_table"](episodes, data["runs"], games)
        self.assertEqual(sum(line.startswith("| starpilot |") for line in table.split("\n")), 4)
        quiet(NS["print_status"], store, games)


# ---------------------------------------------------------------------------------------
# The run dataset, the figures and the table
# ---------------------------------------------------------------------------------------
class TestRunDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = experiment()["store"]
        cls.data = quiet(NS["RunDataset"](cls.store, ["bigfish"]).build)
        cls.episodes = NS["read_csv"](f"{cls.store.dataset_dir}/episodes.csv")
        cls.quality = NS["read_csv"](f"{cls.store.dataset_dir}/model_quality.csv")

    def test_every_evaluation_episode_is_there_once(self):
        expected = 0
        for folder, _, files in os.walk(self.store.game_dir("bigfish")):
            for name in files:
                if name.endswith(".eval.json"):
                    with open(os.path.join(folder, name)) as f:
                        expected += sum(entry["n_episodes"] for entry in json.load(f)["evaluations"].values())
        self.assertEqual(len(self.episodes), expected)
        keys = [(r["run"], r["real_steps"], r["kind"], r["temperature"], r["episode"]) for r in self.episodes]
        self.assertEqual(len(keys), len(set(keys)), "an evaluation episode appears twice")
        self.assertEqual({r["method"] for r in self.episodes}, {"random", "ppo", "simple"})

    def test_rebuilding_changes_nothing(self):
        def contents():
            files = {}
            for name in ("episodes.csv", "model_quality.csv", "runs.json"):
                with open(f"{self.store.dataset_dir}/{name}") as f:
                    files[name] = f.read()
            return files
        before = contents()
        quiet(NS["evaluate_saved_policies"], self.store, ["bigfish"], experiment()["loop"], 4)   # all cached
        quiet(NS["RunDataset"](self.store, ["bigfish"]).build)
        self.assertEqual(contents(), before)

    def test_csv_round_trip_keeps_values_and_types(self):
        row, original = self.episodes[0], self.data["episodes"][0]
        self.assertEqual(row["raw_return"], original["raw_return"])
        self.assertIsInstance(row["level_seed"], int)
        self.assertIsInstance(row["temperature"], float)
        self.assertEqual([r["iteration"] for r in self.quality], [1, 2])
        self.assertIn("edge_score", self.quality[0])
        self.assertIn("overlap_frozen_stepN", self.quality[0])

    def test_curves_have_the_expected_points(self):
        curve = [r for r in self.episodes if r["kind"] == "curve"]
        steps = lambda method: sorted({r["real_steps"] for r in curve if r["method"] == method})
        self.assertEqual(steps("simple"), [300, 600])
        self.assertEqual(steps("ppo"), [512, 1_024])
        self.assertEqual(steps("random"), [0])
        levels = lambda method, at: [r["level_seed"] for r in curve if r["method"] == method and r["real_steps"] == at]
        self.assertEqual(levels("simple", 600), levels("ppo", 1_024))      # both methods play the same levels
        self.assertEqual(levels("simple", 600), levels("random", 0))

    def test_evaluation_levels_were_not_trained_on(self):
        quiet(NS["check_evaluation_levels_are_unseen"], self.store, ["bigfish"])
        # ... and the check does fail when a training level is evaluated:
        level = self.episodes[0]["level_seed"]
        path = f"{experiment()['simple_dir']}/levels_iter01.json"
        with open(path) as f:
            original = f.read()
        try:
            with open(path, "w") as f:
                json.dump(json.loads(original) + [level], f)
            with self.assertRaises(AssertionError):
                quiet(NS["check_evaluation_levels_are_unseen"], self.store, ["bigfish"])
        finally:
            with open(path, "w") as f:
                f.write(original)

    def test_paired_difference_on_known_numbers(self):
        rows = [dict(game="g", method=method, kind="final", temperature=1.0, level_seed=level, raw_return=value)
                for method, values in (("ppo", [1.0, 2.0, 3.0, 4.0]), ("simple", [2.0, 4.0, 6.0, 8.0]))
                for level, value in enumerate(values)]
        mean, low, high, n = NS["paired_difference"](rows, "g")
        self.assertEqual((mean, n), (2.5, 4))
        self.assertTrue(1.0 <= low <= mean <= high <= 4.0)
        self.assertIsNone(NS["paired_difference"](rows, "another game"))

    def test_step_axis_ticks_are_round_numbers(self):
        # The lengths of a short run (which once got ticks at 0 / 1,900 / 3,800), of a smoke
        # run's two methods, of one iteration and of the full run.
        for max_steps in (7_500, 600, 1_024, 6_400, 96_000):
            ax = mock.MagicMock()
            NS["step_ticks"](ax, max_steps)
            ticks = [float(tick) for tick in ax.set_xticks.call_args[0][0]]
            step = ticks[1] - ticks[0]
            leading_digit = step / 10 ** np.floor(np.log10(step))
            self.assertIn(leading_digit, (1.0, 2.0, 5.0), f"a step of {step:,.0f} on an axis up to {max_steps:,} steps")
            self.assertEqual(ticks[0], 0.0)
            self.assertTrue(4 <= len(ticks) <= 7, ticks)
            self.assertGreater(ticks[-1] + step, max_steps)                  # the ticks reach the end of the axis
        ax = mock.MagicMock()
        NS["step_ticks"](ax, 96_000)
        self.assertEqual(list(ax.set_xticklabels.call_args[0][0]), ["0", "20K", "40K", "60K", "80K", "100K"])

    def test_figures_and_table_run_on_the_dataset(self):
        figures = self.store.figures_dir
        os.makedirs(figures, exist_ok=True)
        with open(f"{self.store.dataset_dir}/runs.json") as f:
            runs = json.load(f)
        quiet(NS["plot_learning_curves"], self.episodes, ["bigfish"], f"{figures}/learning_curves.png")
        quiet(NS["plot_final_scores"], self.episodes, ["bigfish"], f"{figures}/final_scores.png")
        quiet(NS["plot_model_quality"], self.quality, ["bigfish"], f"{figures}/model_quality.png")
        simple = next(r for r in runs if r["method"] == "simple")
        quiet(NS["plot_rollout_frames"], self.store, simple, f"{figures}/rollout_frames_bigfish.png")
        table = NS["results_table"](self.episodes, runs, ["bigfish"])
        self.assertEqual(sum(line.startswith("| bigfish |") for line in table.split("\n")), 4)
        self.assertIn("SimPLe - PPO", table)

    def test_run_records(self):
        with open(f"{self.store.dataset_dir}/runs.json") as f:
            runs = {record["method"]: record for record in json.load(f)}
        self.assertTrue(runs["ppo"]["finished"] and runs["simple"]["finished"])
        self.assertEqual((runs["simple"]["iterations_done"], runs["simple"]["real_steps"]), (2, 600))
        self.assertEqual(runs["simple"]["settings"]["game"], "bigfish")


# ---------------------------------------------------------------------------------------
# The reward-head check and the report that prints it
# ---------------------------------------------------------------------------------------
class RewardOracle:
    """Stands in for a world model in the reward check. It knows the reward of the buffer steps
    listed in `known` (it recognises their frames and action) and says "no reward", with
    confidence, for anything else. With `draws_random_numbers` it uses torch's random
    generator on every call, as the stochastic world model does when it predicts."""

    def __init__(self, buffer, known, draws_random_numbers=False):
        self.draws_random_numbers = draws_random_numbers
        self.rewards = {(stack.tobytes(), int(action)): int(reward) for stack, action, reward
                        in zip(buffer._stack(known), buffer.action[known], buffer.reward[known])}

    def eval(self):
        return self

    def __call__(self, stack, action):
        if self.draws_random_numbers:
            torch.rand(1)
        frames = (stack * 255).round().to(torch.uint8).cpu().numpy()
        classes = [self.rewards.get((frame.tobytes(), int(a)), 0) + 1 for frame, a in zip(frames, action.cpu())]
        logits = torch.full((len(classes), 3), -10.0)
        logits[torch.arange(len(classes)), torch.tensor(classes)] = 10.0
        return None, logits.to(stack.device)


class TestRewardHeadCheck(unittest.TestCase):
    """The reward check (4.10) has to tell a head that memorised its training steps from one
    that knows a reward when it sees one. The first bigfish pilot raised the question: its
    head scored 0.00 on held-out rewards and deaths."""

    @classmethod
    def setUpClass(cls):
        cfg = game_config()
        env = NS["make_env"](cfg, stack=True)
        cls.buffer = NS["ReplayBuffer"].from_env(env, NS["make_data_config"](200, 1, "unused", 0), cfg)
        rng = np.random.default_rng(0)
        for _ in range(30):                 # 30 episodes of 6 steps: one reward in each, and a death at its end
            frames = rng.integers(0, 256, size=(7, 3, 64, 64), dtype=np.uint8)      # random frames: no two stacks alike
            cls.buffer.start_episode(frames[0])
            for t, reward in enumerate((0, 0, 1, 0, 0, -1)):
                cls.buffer.add_step(int(rng.integers(15)), reward, frames[t + 1])
        cls.checker = NS["RolloutDiagnostics"](cls.buffer, n_sequences=4, length=5)
        cls.train, cls.holdout = cls.buffer._valid("train"), cls.buffer._valid("holdout")

    def random_state_after(self, checker, call):
        """Torch's random state after `call(checker, model)`, for a model that draws random numbers."""
        model = RewardOracle(self.buffer, self.train, draws_random_numbers=True)
        torch.manual_seed(5)
        call(checker, model)
        return torch.get_rng_state()

    def test_the_buffer_has_events_in_both_splits(self):
        deaths = self.buffer.reward < 0             # every 10th episode is held out (v2 2.1): 3 of the 30
        self.assertEqual((int(deaths[self.holdout].sum()), int(deaths[self.train].sum())), (3, 27))

    def test_a_head_that_memorised_its_training_steps_is_found_out(self):
        report = self.checker.reward_accuracy(RewardOracle(self.buffer, self.train))
        self.assertEqual(report["split"], "holdout")
        for name in ("-1", "+1"):
            self.assertEqual((report[name]["n"], report[name]["argmax_correct"]), (3, 0.0))
            self.assertLess(report[name]["mean_prob"], 0.01)
            self.assertEqual((report["train"][name]["n"], report["train"][name]["argmax_correct"]), (27, 1.0))
            self.assertGreater(report["train"][name]["mean_prob"], 0.99)

    def test_a_head_that_knows_every_step_scores_on_both(self):
        report = self.checker.reward_accuracy(RewardOracle(self.buffer, np.concatenate([self.train, self.holdout])))
        for scores in (report, report["train"]):
            self.assertEqual([scores[name]["argmax_correct"] for name in ("-1", "0", "+1")], [1.0, 1.0, 1.0])

    def test_training_scores_taken_from_the_wrong_split_would_be_noticed(self):
        broken = with_one_line_changed("pg-rollout-diagnostics", 'self._reward_scores(model, "train", n_zero)',
                                       'self._reward_scores(model, split, n_zero)')
        checker = broken["RolloutDiagnostics"](self.buffer, n_sequences=4, length=5)
        report = checker.reward_accuracy(RewardOracle(self.buffer, self.train))
        self.assertEqual(report["train"]["-1"]["argmax_correct"], 0.0)      # the memoriser now looks blind on its own steps

    def test_scoring_the_training_steps_leaves_the_random_stream_alone(self):
        # The held-out scores are all the check computed at first. Adding the training steps
        # must not change where the random stream stands afterwards.
        before = self.random_state_after(self.checker, lambda checker, model: checker._reward_scores(model, "holdout", 256))
        after = self.random_state_after(self.checker, lambda checker, model: checker.reward_accuracy(model))
        self.assertTrue(torch.equal(before, after))

    def test_a_missing_restore_of_the_random_stream_is_noticed(self):
        broken = with_one_line_changed("pg-rollout-diagnostics", "            torch.set_rng_state(cpu_state)\n", "")
        checker = broken["RolloutDiagnostics"](self.buffer, n_sequences=4, length=5)
        before = self.random_state_after(checker, lambda checker, model: checker._reward_scores(model, "holdout", 256))
        after = self.random_state_after(checker, lambda checker, model: checker.reward_accuracy(model))
        self.assertFalse(torch.equal(before, after))


def printed(function, *args, **kwargs):
    """Calls a function and returns what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args, **kwargs)
    return out.getvalue()


class TestReport(unittest.TestCase):
    """The per-iteration report (5.3), for results set to those of the first bigfish pilot:
    the frames passed and the reward head did not."""

    @classmethod
    def setUpClass(cls):
        cls.simple_run = new_simple_run(experiment()["store"])          # the finished smoke run, loaded from its folder
        cls.random_reference = {"returns": [1.0, 1.2, 1.0, 1.24]}  # mean 1.11

    def pilot_entry(self, **changes):
        entry = json.loads(json.dumps(self.simple_run.log["iterations"][-1]))       # a copy of a real saved report
        entry.update(real_return=1.20, real_return_error=0.20, imagined_first=-0.0053, imagined_last=-0.0029)
        entry["checks"]["one_step"]["edge_score"] = 0.77
        entry["checks"]["rollout"].update(split="holdout", overlap=[0.92] * 10, overlap_frozen=[0.45] * 10,
                                          reward_events=11, reward_hits=0, false_alarms=2)
        missed, known = dict(argmax_correct=0.0, mean_prob=0.0), dict(argmax_correct=1.0, mean_prob=0.97)
        entry["checks"]["reward_head"] = {
            "split": "holdout", "-1": dict(n=4, **missed), "0": dict(n=256, **known), "+1": dict(n=8, **missed),
            "train": {"-1": dict(n=43, **known), "0": dict(n=256, **known), "+1": dict(n=40, **known)}}
        entry.update(changes)
        return entry

    def test_the_verdict_names_the_check_that_failed(self):
        text = printed(self.simple_run.print_report, self.pilot_entry(), self.random_reference)
        self.assertIn("[ok] world model moves the objects one step ahead (edge score >= 0.50): 0.77", text)
        self.assertIn("[--] reward head sees rewards and deaths coming", text)
        self.assertIn("-> CHECK the world model: the reward head did not pass.", text)
        self.assertNotIn("objects one step ahead did not pass", text)

    def test_the_report_shows_the_training_steps_and_the_rollout_counts(self):
        text = printed(self.simple_run.print_report, self.pilot_entry(), self.random_reference)
        self.assertIn("reward -1 (holdout steps): n = 4, most likely class right 0.00, avg prob 0.00; "
                      "on the steps it trained on: n = 43, right 1.00, avg prob 0.97", text)
        self.assertIn("rewards and deaths along those rollouts: 0 of 11 predicted at the right step, "
                      "2 predicted where there was none", text)

    def test_a_report_saved_before_the_training_steps_were_scored_still_prints(self):
        entry = self.pilot_entry()
        del entry["checks"]["reward_head"]["train"]                # as the first pilot's notebook saved it
        text = printed(self.simple_run.print_report, entry, self.random_reference)
        self.assertIn("reward -1 (holdout steps): n = 4, most likely class right 0.00, avg prob 0.00\n", text)
        self.assertNotIn("trained on", text)

    def test_the_other_verdicts(self):
        good_head = self.pilot_entry()
        for name in ("-1", "+1"):
            good_head["checks"]["reward_head"][name].update(argmax_correct=0.9, mean_prob=0.8)
        self.assertIn("-> MODEL OK", printed(self.simple_run.print_report, good_head, self.random_reference))
        self.assertIn("-> PROMISING", printed(self.simple_run.print_report, {**good_head, "real_return": 3.0}, self.random_reference))
        flat = {**good_head, "imagined_last": good_head["imagined_first"]}
        self.assertIn("but PPO's imagined reward did not go up", printed(self.simple_run.print_report, flat, self.random_reference))
        blind_but_better = self.pilot_entry(real_return=3.0)
        self.assertIn("the reward head did not pass. The policy is better than random in the real game all the same.",
                      printed(self.simple_run.print_report, blind_but_better, self.random_reference))

    def test_the_run_dataset_accepts_reports_with_and_without_the_new_numbers(self):
        source = experiment()["store"]
        store = smoke_store("older_report")
        shutil.rmtree(store.base)
        shutil.copytree(source.base, store.base)
        log_path = f"{store.simple_dir('bigfish', os.path.basename(experiment()['simple_dir']).split('simple_')[1].rsplit('_seed', 1)[0], 0)}/log.json"
        with open(log_path) as f:
            log = json.load(f)
        del log["iterations"][0]["checks"]["reward_head"]["train"]       # iteration 1 as an earlier notebook saved it
        with open(log_path, "w") as f:
            json.dump(log, f)
        rows = quiet(NS["RunDataset"](store, ["bigfish"]).build)["model_quality"]
        self.assertEqual([row["iteration"] for row in rows], [1, 2])
        self.assertIsNone(rows[0]["reward_zero_train_n"])
        self.assertGreater(rows[1]["reward_zero_train_n"], 0)
        self.assertIsNotNone(rows[1]["rollout_reward_events"])
        quality = NS["read_csv"](f"{store.dataset_dir}/model_quality.csv")       # and it survives the trip through the CSV
        self.assertEqual((quality[0]["reward_zero_train_n"], quality[1]["reward_zero_train_n"]), (None, rows[1]["reward_zero_train_n"]))


# ---------------------------------------------------------------------------------------
# The figures, drawn with the installed matplotlib
# ---------------------------------------------------------------------------------------
def preview_problems(change=None):
    """Draws the preview figures (preview_figures.py) with the installed matplotlib. Returns
    the layout problems found in them and the number of images written.

    It runs in a fresh process, because this one has the matplotlib stand-in installed.
    `change`, a pair (old, new), first replaces one piece of the notebook's figure code: a
    deliberately broken version of it."""
    code = ("import json, sys, preview_figures\n"
            "out, change = sys.argv[1], tuple(sys.argv[2:]) or None\n"
            "drawn = preview_figures.draw_all(out, change)\n"
            "print(json.dumps([problem for _, problems in drawn for problem in problems]))")
    with tempfile.TemporaryDirectory() as out:
        done = subprocess.run([sys.executable, "-c", code, out, *(change or ())], capture_output=True, text=True, cwd=HERE)
        assert done.returncode == 0, done.stderr[-3000:]
        n_images = sum(name.endswith(".png") for _, _, names in os.walk(out) for name in names)
    return json.loads(done.stdout.strip().split("\n")[-1]), n_images


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib is not installed")
class TestFiguresWithMatplotlib(unittest.TestCase):
    """Everywhere else the figure code runs against a stand-in that accepts every call and
    draws nothing. Here the figures are really drawn, from invented datasets the size of a
    full run, and their text is checked for being cut off or printed over other text
    (testing_stubs.layout_problems). The check says nothing else about how they look."""

    def test_every_preview_figure_draws_cleanly(self):
        problems, n_images = preview_problems()
        self.assertEqual(problems, [])
        self.assertEqual(n_images, 14)      # 5 cases: curves and final scores each, model quality in the 4 with a SimPLe run

    def test_a_note_too_long_for_its_panel_is_caught(self):
        # the SimPLe - PPO note put in the panel's title, where it does not fit
        problems, _ = preview_problems(('style_axes(ax, game, note, "game score per episode")',
                                        'style_axes(ax, f"{game}: {note}".replace(chr(10), " "), "", "game score per episode")'))
        self.assertTrue(any("cut off" in problem and "SimPLe - PPO" in problem for problem in problems), problems)

    def test_line_names_printed_over_each_other_are_caught(self):
        # the names kept where both methods finish on the same score, which is where they collide
        problems, _ = preview_problems(("            return\n    for method, point in ends.items():",
                                        "            pass\n    for method, point in ends.items():"))
        self.assertTrue(any("printed over each other" in problem and "PPO" in problem and "SimPLe" in problem
                            for problem in problems), problems)

    def test_a_legend_on_the_data_is_caught(self):
        # the legend inside the panel: in a pilot run it lands on SimPLe's only point
        problems, _ = preview_problems(("        label_line_ends(ax, ends)\n", '        ax.legend(loc="upper left")\n'))
        self.assertTrue(any("legend lies on the data" in problem for problem in problems), problems)


if __name__ == "__main__":
    unittest.main()
