"""Test doubles for running the Procgen notebook without Procgen, gymnasium or matplotlib.

Procgen cannot be run on this machine, and the tests should need only torch and numpy (see
CLAUDE.md). So the unit tests and the dry run execute the notebook's own cells against:

- `FakeProcgenGym3Env`: a small sprite game behind Procgen's gym3 interface. It copies the
  engine behaviours the notebook depends on (listed in its docstring).
- Minimal stand-ins for the parts of `gymnasium` and `matplotlib.pyplot` the notebook uses.

Where matplotlib is installed, the figures can also be drawn for real instead of against the
stand-in: `use_real_matplotlib` sets that up, `layout_problems` checks the text of a drawn
figure, and `add_caption_strip` marks each saved image with what data it shows.

Nothing in this file goes into the notebook.
"""

import inspect
import json
import sys
import time
import traceback
import types
from unittest import mock

import numpy as np

# ---------------------------------------------------------------------------------------
# gymnasium stand-in
# ---------------------------------------------------------------------------------------


class Box:
    """`gymnasium.spaces.Box`, reduced to the attributes the notebook reads."""

    def __init__(self, low, high, shape, dtype):
        self.low, self.high, self.shape, self.dtype = low, high, tuple(shape), dtype


class Discrete:
    """`gymnasium.spaces.Discrete`. Like the real one, `n` is a NumPy integer, not a Python int."""

    def __init__(self, n):
        self.n = np.int64(n)

    def __repr__(self):
        return f"Discrete({self.n})"


class Env:
    """`gymnasium.Env`."""

    @property
    def unwrapped(self):
        return self

    def close(self):
        pass


class Wrapper(Env):
    """`gymnasium.Wrapper` as in Gymnasium 1.x: the two spaces are forwarded to the wrapped
    env unless the wrapper sets its own, and no other attribute is forwarded."""

    def __init__(self, env):
        assert isinstance(env, Env), f"Expected env to be a `gymnasium.Env` but got {type(env)}"
        self.env = env
        self._action_space = self._observation_space = None

    @property
    def action_space(self):
        return self.env.action_space if self._action_space is None else self._action_space

    @action_space.setter
    def action_space(self, value):
        self._action_space = value

    @property
    def observation_space(self):
        return self.env.observation_space if self._observation_space is None else self._observation_space

    @observation_space.setter
    def observation_space(self, value):
        self._observation_space = value

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        return self.env.close()


def make_gymnasium_stub():
    """Returns stand-in modules for `gymnasium` and `gymnasium.spaces`."""
    gym_module = types.ModuleType("gymnasium")
    spaces_module = types.ModuleType("gymnasium.spaces")
    spaces_module.Box, spaces_module.Discrete = Box, Discrete
    gym_module.Env, gym_module.Wrapper, gym_module.spaces = Env, Wrapper, spaces_module
    return gym_module, spaces_module


# ---------------------------------------------------------------------------------------
# matplotlib: the stand-in, and helpers for drawing with the real library
# ---------------------------------------------------------------------------------------


def make_pyplot_stub():
    """Returns stand-ins for `matplotlib` and `matplotlib.pyplot`. Every call is accepted and
    nothing is drawn, so figure code is exercised for its data handling only."""
    plt = mock.MagicMock(name="matplotlib.pyplot")

    def subplots(nrows=1, ncols=1, squeeze=True, figsize=(6.4, 4.8), **kwargs):
        axes = np.empty((nrows, ncols), dtype=object)
        for row in range(nrows):
            for col in range(ncols):
                axes[row, col] = mock.MagicMock(name=f"axes[{row},{col}]")
                axes[row, col].get_xlim.return_value = axes[row, col].get_ylim.return_value = (0.0, 1.0)
                axes[row, col].get_legend_handles_labels.return_value = ([], [])
        figure = mock.MagicMock(name="figure")
        figure.get_figwidth.return_value, figure.get_figheight.return_value = figsize
        if squeeze and nrows == 1 and ncols == 1:
            return figure, axes[0, 0]
        if squeeze and (nrows == 1 or ncols == 1):
            return figure, axes.ravel()
        return figure, axes

    plt.subplots.side_effect = subplots
    matplotlib_module = types.ModuleType("matplotlib")
    matplotlib_module.pyplot = plt
    return matplotlib_module, plt


def use_real_matplotlib(on_show=None):
    """Returns the installed `matplotlib.pyplot`, set up to draw off screen (the Agg backend),
    for looking at the figures instead of only running their code.

    Off screen there is no window for `plt.show()` to open, so it is made to close the open
    figures instead. Colab's inline display does the same once it has shown them, and it
    keeps a long run from piling up open figures. `on_show`, if given, is called with each
    figure just before it is closed, which is how a caller inspects what was drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def show(*args, **kwargs):
        for number in plt.get_fignums():
            if on_show is not None:
                on_show(plt.figure(number))
        plt.close("all")

    plt.show = show
    return plt


def layout_problems(fig) -> list:
    """What is visibly wrong with the text of a drawn figure. Three things are looked for:
    a text cut off at the figure's edge, two texts printed over each other, and a legend
    lying on a line or a point. Returns one sentence per problem, so an empty list means
    none was found. It does not judge anything else about how a figure looks."""
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    not_drawn = set()                    # labels of ticks outside the axis limits exist as texts but are never drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            slack = 1e-9 * (high - low)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low - slack <= tick.get_loc() <= high + slack:
                    not_drawn.update((id(tick.label1), id(tick.label2)))
    texts = []
    for text in fig.findobj(Text):
        shown = text.get_visible() and text.get_text().strip() and (text.axes is None or text.axes.get_visible())
        if shown and id(text) not in not_drawn:
            texts.append((text.get_text().replace("\n", " / "), text.get_window_extent(renderer)))

    problems = []
    for words, box in texts:
        if box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1:
            problems.append(f"cut off at the figure's edge: '{words}'")
    for number, (words, box) in enumerate(texts):
        for other_words, other_box in texts[number + 1:]:
            shared_width = min(box.x1, other_box.x1) - max(box.x0, other_box.x0)
            shared_height = min(box.y1, other_box.y1) - max(box.y0, other_box.y0)
            if shared_width > 2 and shared_height > 2:               # pixels; texts that only touch are fine
                problems.append(f"printed over each other: '{words}' and '{other_words}'")
    for ax in fig.axes:
        for legend in [ax.get_legend()] + list(fig.legends):
            if legend is None or not ax.get_visible():
                continue
            box = legend.get_window_extent(renderer)
            for line in ax.get_lines():
                drawn = line.get_transform().transform_path(line.get_path())
                if drawn.intersects_bbox(box, filled=False) or box.count_contains(drawn.vertices):
                    problems.append(f"a legend lies on the data of the panel '{ax.get_title(loc='left') or ax.get_title()}'")
                    break
    return problems


def add_caption_strip(path, note):
    """Adds a grey strip under a saved figure that says what data it was drawn from.

    Figures made here come from the stand-in game or from invented numbers. Their titles and
    axes are the real ones, so without the strip a preview could be taken for a result. The
    figure itself is not touched: the strip is added below it."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.open(path).convert("RGB")
    font = ImageFont.load_default(size=max(image.width // 60, 16))
    draw = ImageDraw.Draw(image)
    lines, margin = [""], font.size
    for word in note.split():                       # wrap the note to the figure's width
        longer = (lines[-1] + " " + word).strip()
        if lines[-1] and draw.textlength(longer, font=font) > image.width - 2 * margin:
            lines.append(word)
        else:
            lines[-1] = longer
    line_height = int(font.size * 1.4)
    strip = Image.new("RGB", (image.width, image.height + len(lines) * line_height + margin), "#f0f0f0")
    strip.paste(image, (0, 0))
    draw = ImageDraw.Draw(strip)
    for number, line in enumerate(lines):
        draw.text((margin, image.height + margin // 2 + number * line_height), line, fill="#555555", font=font)
    strip.save(path)


# ---------------------------------------------------------------------------------------
# Procgen stand-in
# ---------------------------------------------------------------------------------------

ENV_NAMES = ["bigfish", "bossfight", "caveflyer", "chaser", "climber", "coinrun", "dodgeball", "fruitbot",
             "heist", "jumper", "leaper", "maze", "miner", "ninja", "plunder", "starpilot"]
DISTRIBUTION_MODES = ("easy", "hard", "extreme", "memory", "exploration")
# Step limits from the real game sources (procgen/src/game.cpp and games/*.cpp).
TIME_LIMITS = {"bigfish": 6000, "bossfight": 4000, "plunder": 4000, "leaper": 500, "maze": 500}
DEFAULT_TIME_LIMIT = 1000
N_ACTIONS = 15
FRAME = 64


def _texture(kind, theme, size):
    """A fixed random texture with a dark outline. The outline (value 10) is darker than the
    notebook's foreground threshold, like the dark edges of real Procgen sprites."""
    rng = np.random.default_rng([kind, theme, size])
    texture = rng.integers(60, 256, size=(size, size, 3), dtype=np.uint8)
    texture[0, :], texture[-1, :], texture[:, 0], texture[:, -1] = 10, 10, 10, 10
    return texture


class FakeGame:
    """One environment of the fake engine.

    The agent (7x7) moves 2 pixels per step. Food (6x6) gives +1 and reappears elsewhere;
    the sixth food completes the level and pays a +10 bonus on that same step. Enemies (7x7)
    enter from the left or right edge at random and cross the screen at less than a pixel and
    a half per step; touching one ends the episode with no reward. Reaching the step limit
    ends the episode too.
    """

    AGENT, FOOD, ENEMY = 7, 6, 7
    N_FOODS = 4
    AGENT_SPEED = 2.0
    SPAWN_PROBABILITY = 0.06          # per step; bigfish spawns on about 1 step in 10
    FOOD_TO_WIN = 6
    FOOD_REWARD, COMPLETION_BONUS = 1.0, 10.0

    def __init__(self, env_name, options, level_seed_generator):
        self.options = options
        self.timeout = TIME_LIMITS.get(env_name, DEFAULT_TIME_LIMIT)
        self.level_seed_generator = level_seed_generator
        self.current_level_seed = 0
        self.prev_level_seed = 0
        self.level_complete = False
        self.reward = 0.0
        self.done = True                # the first observation after construction has first=True
        self.reset()

    # ---- level generation ----
    def reset(self):
        """Starts a new level. Each reset draws exactly one level seed, as in game.cpp."""
        low, high = self.options["level_seed_low"], self.options["level_seed_high"]
        self.current_level_seed = int(self.level_seed_generator.integers(low, high))
        self.rand = np.random.default_rng(self.current_level_seed)    # all in-episode randomness
        self.theme = 0 if self.options["restrict_themes"] else int(self.rand.integers(3))
        self.background = (np.zeros(3, np.uint8) if not self.options["use_backgrounds"]
                           else self.rand.integers(40, 110, size=3).astype(np.uint8))
        self.agent = np.array([FRAME / 2 - self.AGENT / 2, FRAME / 2 - self.AGENT / 2])     # (x, y) of top-left
        self.foods = [self._free_spot(self.FOOD) for _ in range(self.N_FOODS)]
        self.enemies = []
        for _ in range(int(self.rand.integers(1, 3))):
            self._spawn_enemy(at_edge=False)
        self.foods_eaten = 0
        self.cur_time = 0

    def _free_spot(self, size):
        while True:
            spot = self.rand.uniform(2, FRAME - size - 2, size=2)
            if not self._touching(spot, size, self.agent, self.AGENT, margin=4):
                return spot

    def _spawn_enemy(self, at_edge=True):
        speed = float(self.rand.uniform(0.4, 1.4)) * (1 if self.rand.random() < 0.5 else -1)
        y = float(self.rand.uniform(0, FRAME - self.ENEMY))
        if at_edge:
            x = -self.ENEMY + 1.0 if speed > 0 else FRAME - 1.0
        else:
            x = float(self.rand.uniform(0, FRAME - self.ENEMY))
            if self._touching(np.array([x, y]), self.ENEMY, self.agent, self.AGENT, margin=12):
                return                                              # too close to the agent: skip it
        self.enemies.append({"position": np.array([x, y]), "speed": speed})

    @staticmethod
    def _touching(a, a_size, b, b_size, margin=0):
        return bool(a[0] < b[0] + b_size + margin and b[0] < a[0] + a_size + margin
                    and a[1] < b[1] + b_size + margin and b[1] < a[1] + a_size + margin)

    # ---- one step ----
    def step(self, action):
        """Mirrors Game::step in game.cpp: advance, then reset straight away if the episode ended."""
        force_reset = action == -1
        if force_reset:
            action = 4                                              # the no-op, as in the real engine
        self.cur_time += 1
        self.reward, self.level_complete = 0.0, False

        if action < 9:                                              # 9 movement actions; 9-14 do nothing here
            move = np.array([action // 3 - 1, -(action % 3 - 1)], dtype=float)
            self.agent = np.clip(self.agent + self.AGENT_SPEED * move, 0, FRAME - self.AGENT)
        for enemy in self.enemies:
            enemy["position"][0] += enemy["speed"]
        self.enemies = [e for e in self.enemies if -self.ENEMY < e["position"][0] < FRAME]
        if self.rand.random() < self.SPAWN_PROBABILITY:
            self._spawn_enemy()

        done = False
        for index, food in enumerate(self.foods):
            if self._touching(self.agent, self.AGENT, food, self.FOOD):
                self.reward += self.FOOD_REWARD
                self.foods_eaten += 1
                self.foods[index] = self._free_spot(self.FOOD)
        if self.foods_eaten >= self.FOOD_TO_WIN:
            self.reward += self.COMPLETION_BONUS
            self.level_complete = done = True
        if any(self._touching(self.agent, self.AGENT, e["position"], self.ENEMY) for e in self.enemies):
            done = True

        self.done = done or force_reset or self.cur_time >= self.timeout
        self.prev_level_seed = self.current_level_seed
        if self.done:
            self.reset()        # reward, done and level_complete survive: they describe the finished episode

    def render(self, out):
        out[:] = self.background
        sprites = [(food, self.FOOD, 0) for food in self.foods]
        sprites += [(enemy["position"], self.ENEMY, 1) for enemy in self.enemies]
        sprites += [(self.agent, self.AGENT, 2)]
        for position, size, kind in sprites:
            texture = _texture(kind, self.theme, size)
            x, y = int(np.floor(position[0])), int(np.floor(position[1]))
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + size, FRAME), min(y + size, FRAME)
            if x0 < x1 and y0 < y1:
                out[y0:y1, x0:x1] = texture[y0 - y:y1 - y, x0 - x:x1 - x]


class FakeProcgenGym3Env:
    """Stands in for `procgen.ProcgenGym3Env`. Behaviours copied from the real engine, with the
    source file each one was read from:

    - `observe()` -> `(rew, {"rgb": (num, 64, 64, 3) uint8}, first)`; `act` needs a NumPy array of
      shape `(num,)` and casts it to int32 (procgen/env.py, gym3/libenv.py).
    - When an episode ends the engine resets before it renders, so the frame that comes back
      with `first=True` is the NEW level's first frame, with the finished episode's last reward.
      The finished episode's last frame is never shown (game.cpp).
    - The first observation after construction has `first=True` and reward 0 (game.cpp).
    - `get_info()` gives `prev_level_seed`, `prev_level_complete` and `level_seed` per env, valid
      on the `first=True` observation (game.cpp, vecgame.cpp).
    - Env i's level seeds come from its own generator, seeded with the i-th draw of a generator
      seeded with `rand_seed`. Every reset uses exactly one draw. In-episode randomness is seeded
      by the level seed, so a level replays identically for identical actions (vecgame.cpp).
    - Options must be plain Python values; a NumPy integer is rejected (gym3/libenv.py).
    - Action -1 forces a reset after one no-op step (game.cpp).
    - `close()` frees the engine; using it afterwards is an error.

    Stricter than the real engine in one way, on purpose: `observe()` hands out its internal
    arrays without copying, and the next step overwrites them. Code that forgets to copy a
    frame it wants to keep fails here.
    """

    def __init__(self, num, env_name, center_agent=True, use_backgrounds=True, use_monochrome_assets=False,
                 restrict_themes=False, use_generated_assets=False, paint_vel_info=False,
                 distribution_mode="hard", **kwargs):
        defaults = dict(debug=False, rand_seed=None, num_levels=0, start_level=0, use_sequential_levels=False,
                        debug_mode=0, resource_root=None, num_threads=4, render_mode=None)
        unknown = sorted(set(kwargs) - set(defaults))
        if unknown:
            raise TypeError(f"__init__() got an unexpected keyword argument {unknown[0]!r}")
        settings = {**defaults, **kwargs}
        assert distribution_mode in DISTRIBUTION_MODES, f'"{distribution_mode}" is not a valid distribution mode.'
        assert env_name in ENV_NAMES, f"unknown environment {env_name!r}"
        for name in ("num_levels", "start_level", "num_threads", "debug_mode"):
            assert type(settings[name]) is int, f"unsupported value {settings[name]!r} for option {name}"
        assert type(num) is int and num >= 1, f"unsupported value {num!r} for num"
        rand_seed = settings["rand_seed"]
        if rand_seed is None:
            rand_seed = int(np.random.SeedSequence().generate_state(1)[0] % (2 ** 31 - 1))
        assert type(rand_seed) is int, f"unsupported value {rand_seed!r} for option rand_seed"
        assert -2 ** 31 < rand_seed < 2 ** 31
        assert settings["start_level"] >= 0

        if settings["num_levels"] == 0:
            low, high = 0, 2 ** 31 - 1
        else:
            low, high = settings["start_level"], settings["start_level"] + settings["num_levels"]
        options = dict(use_backgrounds=bool(use_backgrounds), restrict_themes=bool(restrict_themes),
                       level_seed_low=low, level_seed_high=high)

        self.num = num
        self.closed = False
        self.ac_space = types.SimpleNamespace(eltype=types.SimpleNamespace(n=N_ACTIONS))
        master = np.random.default_rng(rand_seed)
        generator_seeds = [int(master.integers(0, 2 ** 31 - 1)) for _ in range(num)]
        self._games = [FakeGame(env_name, options, np.random.default_rng(seed)) for seed in generator_seeds]
        self._rew = np.zeros(num, dtype=np.float32)
        self._first = np.ones(num, dtype=bool)
        self._rgb = np.zeros((num, FRAME, FRAME, 3), dtype=np.uint8)
        self._refresh()

    def _refresh(self):
        for index, game in enumerate(self._games):
            self._rew[index] = game.reward
            self._first[index] = game.done
            game.render(self._rgb[index])

    def _check_open(self):
        assert not self.closed, "the environment was closed"

    def act(self, ac):
        self._check_open()
        assert isinstance(ac, np.ndarray), "act() needs a NumPy array (it calls ac.astype)"
        ac = ac.astype(np.int32)
        assert ac.shape == (self.num,), f"action shape did not match expected={(self.num,)} actual={ac.shape}"
        for game, action in zip(self._games, ac):
            assert -1 <= int(action) < N_ACTIONS, f"action {action} out of range"
            game.step(int(action))
        self._refresh()

    def observe(self):
        self._check_open()
        return self._rew, {"rgb": self._rgb}, self._first

    def get_info(self):
        self._check_open()
        return [{"prev_level_seed": np.int32(game.prev_level_seed),
                 "prev_level_complete": np.uint8(game.level_complete),
                 "level_seed": np.int32(game.current_level_seed)} for game in self._games]

    def close(self):
        self.closed = True


def make_procgen_stub():
    """Returns a stand-in module for `procgen`."""
    module = types.ModuleType("procgen")
    module.ProcgenGym3Env = FakeProcgenGym3Env
    return module


# ---------------------------------------------------------------------------------------
# Running notebook cells
# ---------------------------------------------------------------------------------------


def install_stubs(real_matplotlib=False, on_show=None):
    """Puts the stand-in modules where `import` will find them and returns pyplot.

    pyplot is the stand-in unless `real_matplotlib` is set. Then it is the installed library
    drawing off screen, so the figures are really drawn and saved, and `on_show` is called
    with each of them (see use_real_matplotlib). Procgen and gymnasium are stand-ins either way."""
    gym_module, spaces_module = make_gymnasium_stub()
    sys.modules.update({"gymnasium": gym_module, "gymnasium.spaces": spaces_module, "procgen": make_procgen_stub()})
    if real_matplotlib:
        return use_real_matplotlib(on_show)
    matplotlib_module, plt = make_pyplot_stub()
    sys.modules.update({"matplotlib": matplotlib_module, "matplotlib.pyplot": plt})
    return plt


def load_cells(notebook):
    """`notebook` is a path or an already loaded notebook dict. Returns the code cells as
    dicts with `index`, `id`, `tags` and `source`."""
    if isinstance(notebook, str):
        with open(notebook) as f:
            notebook = json.load(f)
    cells = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            cells.append({"index": index, "id": cell.get("id", ""), "tags": cell.get("metadata", {}).get("tags", []),
                          "source": "".join(cell["source"])})
    return cells


def evaluate_annotations(obj):
    """Evaluates the annotations of a function, or of a class and its methods.

    Colab runs Python 3.13, where annotations are evaluated when a function is defined. The
    local venv runs 3.14, where they are evaluated only on request. Asking for them right
    after a cell runs brings back the 3.13 behaviour: an annotation that names something not
    yet defined raises NameError here instead of on Colab.
    """
    if inspect.isfunction(obj):
        inspect.get_annotations(obj)
    elif inspect.isclass(obj):
        inspect.get_annotations(obj)
        for member in vars(obj).values():
            member = getattr(member, "__func__", member)            # classmethod and staticmethod
            member = getattr(member, "fget", member) or member      # property
            if inspect.isfunction(member):
                inspect.get_annotations(member)


def run_cell(cell, namespace):
    """Executes one code cell in `namespace`, then evaluates the annotations of what it defined."""
    before = dict(namespace)
    exec(compile(cell["source"], f"<cell {cell['index']} {cell['id']}>", "exec"), namespace)
    for name, value in list(namespace.items()):
        if before.get(name) is not value and getattr(value, "__module__", None) == namespace.get("__name__"):
            evaluate_annotations(value)


def run_cells(cells, namespace, tags=None, hooks=None, verbose=True):
    """Executes cells in order (only those carrying one of `tags`, if given). `hooks` maps a
    cell id to a function called with the namespace right after that cell ran, which is how a
    test changes a setting. Returns one `(index, id, tags, status, seconds, detail)` row per
    executed cell; stops at the first error."""
    rows = []
    for cell in cells:
        if tags is not None and not set(tags) & set(cell["tags"]):
            continue
        start = time.time()
        try:
            run_cell(cell, namespace)
            if hooks and cell["id"] in hooks:
                hooks[cell["id"]](namespace)
            rows.append((cell["index"], cell["id"], cell["tags"], "ran", time.time() - start, ""))
        except BaseException as error:                              # includes AssertionError and SystemExit
            frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename.startswith("<cell")]
            where = "; ".join(f"{f.filename} line {f.lineno} in {f.name}" for f in frames[-3:])
            detail = f"{type(error).__name__}: {str(error)[:400]}\n      at {where}"
            rows.append((cell["index"], cell["id"], cell["tags"], "RAISED", time.time() - start, detail))
            if verbose:
                print(f"\n!!!!! cell {cell['index']} ({cell['id']}) raised {detail}\n", flush=True)
            break
    return rows
