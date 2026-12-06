---
abstract: |
  We introduce Procgen Benchmark, a suite of 16 procedurally generated
  game-like environments designed to benchmark both sample efficiency
  and generalization in reinforcement learning. We believe that the
  community will benefit from increased access to high quality training
  environments, and we provide detailed experimental protocols for using
  this benchmark. We empirically demonstrate that diverse environment
  distributions are essential to adequately train and evaluate RL
  agents, thereby motivating the extensive use of procedural content
  generation. We then use this benchmark to investigate the effects of
  scaling model size, finding that larger models significantly improve
  both sample efficiency and generalization.
bibliography:
- leveraging_procgen.bib
---

# Introduction

Generalization remains one of the most fundamental challenges in deep
reinforcement learning. In several recent studies
[@study_overfitting; @coinrun; @illuminating_gen; @obstacle], agents
exhibit the capacity to overfit to remarkably large training sets. This
evidence raises the possibility that overfitting pervades classic
benchmarks like the Arcade Learning Environment (ALE) [@ale], which has
long served as a gold standard in RL. While the diversity between games
in the ALE is one of the benchmark's greatest strengths, the low
emphasis on generalization presents a significant drawback. Previous
work has sought to alleviate overfitting in the ALE by introducing
sticky actions [@machado18arcade] or by embedding natural videos as
backgrounds [@natural_ale], but these methods only superficially address
the underlying problem --- that agents perpetually encounter
near-identical states. For each game the question must be asked: are
agents robustly learning a relevant skill, or are they approximately
memorizing specific trajectories?

There have been several investigations of generalization in RL
[@gen_dqn; @assess_gen_rl; @dissect_overfitting; @lee2019simple], but
progress has largely proved elusive. Arguably one of the principal
setbacks has been the lack of environments well-suited to measure
generalization. While previously mentioned studies
[@study_overfitting; @coinrun; @illuminating_gen; @obstacle] reveal
intriguing trends, it is hard to draw general conclusions from so few
environments.

We seek the best of both worlds: a benchmark with overall diversity
comparable to the ALE, comprised of environments that fundamentally
require generalization. We have created Procgen Benchmark to fulfill
this need. This benchmark is ideal for evaluating generalization, as
distinct training and test sets can be generated for each environment.
This benchmark is also well-suited to evaluate sample efficiency, as all
environments pose diverse and compelling challenges for RL agents. The
environments' intrinsic diversity demands that agents learn robust
policies; overfitting to narrow regions in state space will not suffice.
Put differently, the ability to generalize becomes an integral component
of success when agents are faced with ever-changing levels. All
environments are open-source and can be found at
<https://github.com/openai/procgen>.

<figure id="fig:all_screenshots">
<figure>
<p><img src="screenshots/coinrun_screenshot.jpg" alt="image" /> <img
src="screenshots/starpilot_screenshot.jpg" alt="image" /> <img
src="screenshots/caveflyer_screenshot.jpg" alt="image" /> <img
src="screenshots/dodgeball_screenshot.jpg" alt="image" /></p>
</figure>
<figure>
<p><img src="screenshots/fruitbot_screenshot.jpg" alt="image" /> <img
src="screenshots/orbeater_screenshot.jpg" alt="image" /> <img
src="screenshots/miner_screenshot.jpg" alt="image" /> <img
src="screenshots/jumper_screenshot.jpg" alt="image" /></p>
</figure>
<figure>
<p><img src="screenshots/leaper_screenshot.jpg" alt="image" /> <img
src="screenshots/maze_screenshot.jpg" alt="image" /> <img
src="screenshots/bigfish_screenshot.jpg" alt="image" /> <img
src="screenshots/heist_screenshot.jpg" alt="image" /></p>
</figure>
<figure>
<p><img src="screenshots/climber_screenshot.jpg" alt="image" /> <img
src="screenshots/plunder_screenshot.jpg" alt="image" /> <img
src="screenshots/ninja_screenshot.jpg" alt="image" /> <img
src="screenshots/bossfight_screenshot.jpg" alt="image" /></p>
</figure>
<figcaption>Screenshots from each game in Procgen
Benchmark.</figcaption>
</figure>

# Procgen Benchmark

Procgen Benchmark consists of 16 unique environments designed to measure
both sample efficiency and generalization in reinforcement learning.
These environments greatly benefit from the use of procedural content
generation, the algorithmic creation of a near-infinite supply of highly
randomized content. In these environments, employing procedural
generation is far more effective than relying on fixed, human-designed
content.

Procedural generation logic governs the level layout
[@johnson2010cellular], the selection of game assets, the location and
spawn times of entities, and other game-specific details. To master any
one of these environments, agents must learn a policy that is robust
across all axes of variation. Learning such a policy is both more
challenging and more relevant than overfitting to a handful of fixed
levels. Screenshots from each environment are shown in
[1](#fig:all_screenshots){reference-type="ref+Label"
reference="fig:all_screenshots"}. We note that the state transition
function is deterministic in all environments.[^1]

## Environment Desiderata

We designed all environments to satisfy the following criteria.\
**High Diversity:** Procedural generation logic is given maximal
freedom, subject to basic design constraints. The diversity in the
resulting level distributions presents agents with meaningful
generalization challenges.\
**Fast Evaluation:** Environment difficulty is calibrated such that
baseline agents make significant progress training over 200M timesteps.
Moreover, the environments are optimized to perform thousands of steps
per second on a single CPU core, including the time required to render
observations. This enables a fast experimental pipeline.\
**Tunable Difficulty:** All environments support two well-calibrated
difficulty settings: easy and hard. This difficulty refers to the level
distribution and not to individual levels; in both settings, the
difficulty of individual levels has high variance. Unless otherwise
specified, we report results using the hard difficulty setting. We make
the easy difficulty setting available for those with limited access to
compute power, as it reduces the resources required to train agents by
roughly a factor of 8.\
**Level Solvability:** The procedural generation in each environment
strives to make all levels solvable, but this is not strictly
guaranteed. For each environment, greater than 99% of levels are
believed to be solvable.\
**Emphasis on Visual Recognition and Motor Control:** In keeping with
precedent, environments mimic the style of many Atari and Gym Retro
[@gymretro] games. Performing well primarily depends on identifying
critical assets in the observation space and enacting appropriate low
level motor responses.\
**Shared Action and Observation Space:** To support a unified training
pipeline, all environments use a discrete 15 dimensional action space
and produce $64\times64\times3$ RGB observations. Some environments
include no-op actions to accommodate the shared action space.\
**Tunable Dependence on Exploration:** These environments were designed
to be tractable for baseline RL agents without the need for custom
exploratory rewards. However, many of these environments can be made
into more challenging exploration tasks if desired. See
[9.1](#appendix:exploration){reference-type="ref+Label"
reference="appendix:exploration"} for a discussion on evaluating
exploration capability.\
**Tunable Dependence on Memory:** These environments were designed to
require minimal use of memory, in order to isolate the challenges in RL.
However, several environments include variants that do test the use of
memory, as we discuss in
[9.2](#appendix:memory){reference-type="ref+Label"
reference="appendix:memory"}.\
By satisfying these requirements, we believe Procgen Benchmark will be a
valuable tool in RL research. Descriptions of each specific environment
can be found in [8](#appendix:env_disc){reference-type="ref+Label"
reference="appendix:env_disc"}.

![Generalization performance in each environment as a function of
training set size. We report the mean raw episodic return, where each
episode includes a single level. The mean and standard deviation is
shown across 4 seeds.](figures/gen_all.pdf){#fig:gen_all
width="\\textwidth"}

## Experimental Protocols {#sec:protocols}

By default, we train agents using Proximal Policy Optimization [@ppo]
for 200M timesteps. While this timestep choice is arbitrary, it follows
the precedent set by the ALE. It is also experimentally convenient:
training for 200M timesteps with PPO on a single Procgen environment
requires approximately 24 GPU-hrs and 60 CPU-hrs. We consider this a
reasonable and practical computational cost. To further reduce training
time at the cost of experimental complexity, environments can be set to
the easy difficulty. We recommend training easy difficulty environments
for 25M timesteps, which requires approximately 3 GPU-hrs with our
implementation of PPO.

When evaluating sample efficiency, we train and test agents on the full
distribution of levels in each environment. When evaluating
generalization, we train on a finite set of levels and we test on the
full distribution of levels. Unless otherwise specified, we use a
training set of 500 levels to evaluate generalization in each
environment. For easy difficulty environments, we recommend using
training sets of 200 levels. We report results on easy difficulty
environments in [16](#appendix:easy){reference-type="ref+Label"
reference="appendix:easy"}.

When it is necessary to report a single score across Procgen Benchmark,
we calculate the mean normalized return. For each environment, we define
the normalized return to be
$R_{norm} = (R - R_{min}) / (R_{max} - R_{min})$, where $R$ is the raw
expected return and $R_{min}$ and $R_{max}$ are constants chosen to
approximately bound $R$. Under this definition, the normalized return
will almost always fall between 0 and 1. We use the mean normalized
return as it provides a better signal than the median, and since there
is no need to be robust to outliers. We designed all environments to
have similar difficulties in order to prevent a small subset from
dominating this signal. See
[10](#appendix:norm_constants){reference-type="ref+Label"
reference="appendix:norm_constants"} for a list of normalization
constants and a discussion on their selection.

## Hyperparameter Selection

In deep RL, hyperparameter tuning is often the difference between great
and mediocre results. Unfortunately, this process can be costly in both
time and computation. For those who are more comfortable with the
existing ALE benchmark, minimal hyperparameter tuning should be required
to train on Procgen environments. This is partially by design, as
Procgen Benchmark heavily draws inspiration from the ALE and Gym Retro.
To provide a point of comparison, we evaluate our Procgen-tuned
implementation of PPO on the ALE, and we achieve competitive
performance. Detailed results are shown in
[13](#appendix:atari){reference-type="ref+Label"
reference="appendix:atari"}.

As a convenience, we choose not to use any frame stacking in Procgen
experiments, as we find this only minimally impacts performance. See
[15](#appendix:frame_stack){reference-type="ref+Label"
reference="appendix:frame_stack"} for further discussion. By default, we
train agents with the convolutional architecture found in IMPALA
[@impala], as we find this architecture strikes a reasonable balance
between performance and compute requirements. We note that smaller
architectures often struggle to train when faced with the high diversity
of Procgen environments, a trend we explore further in
[4](#sec:network_size){reference-type="ref+Label"
reference="sec:network_size"}.

![Train and test performance when training with a deterministic sequence
of levels. We report the mean raw episodic return, where each episode
may include many sequential levels. The mean and standard deviation is
shown across 4 seeds.](figures/seq.pdf){#fig:seq width="\\textwidth"}

# Generalization Experiments {#sec:eval_gen}

## Level Requirements {#sec:level_gen}

We first evaluate the impact of training set size on generalization. For
each environment, we construct several training sets ranging in size
from 100 to 100,000 levels. We train agents for 200M timesteps on each
training set using PPO, and we measure performance on held out levels.
Results are shown in [2](#fig:gen_all){reference-type="ref+Label"
reference="fig:gen_all"}. See
[11](#appendix:hyperparameters){reference-type="ref+Label"
reference="appendix:hyperparameters"} for a list of hyperparameters and
[12](#appendix:gen_test_curves){reference-type="ref+Label"
reference="appendix:gen_test_curves"} for test curves from each training
set.

We find that agents strongly overfit to small training sets in almost
all cases. To close the generalization gap, agents need access to as
many as 10,000 levels. A peculiar trend emerges in many environments:
past a certain threshold, training performance improves as the training
set grows. This runs counter to trends found in supervised learning,
where training performance commonly decreases with the size of the
training set. We attribute this trend to the implicit curriculum
provided by the distribution of levels. A larger training set can
improve training performance if the agent learns to generalize even
across levels in the training set. This effect was previously reported
by [@coinrun], and we now corroborate those results with a larger number
of environments.

## An Ablation with Deterministic Levels

To fully emphasize the significance of procedural generation, we conduct
a simple ablation study. Instead of re-sampling a new level at the start
of every episode, we train agents on a fixed sequence of levels. In each
episode, the agent begins on the first level. When the agent
successfully completes a level, it progresses to the next level. If the
agent fails at any point, the episode terminates. With this setup, the
agent can reach arbitrarily many levels, though in practice it rarely
progresses beyond the $20\textsuperscript{th}$ level in any environment.
This approximately mimics the training setup of the ALE. To make
training more tractable in this setting, we use the easy environment
difficulty.

<figure id="fig:gen500">
<figure>
<embed src="figures/gen500_all.pdf" />
</figure>
<figure>
<embed src="figures/gen500_mean.pdf" />
</figure>
<figcaption>Generalization performance from 500 levels in each
environment. The mean and standard deviation is shown across 3
seeds.</figcaption>
</figure>

At test time, we simply remove the determinism in the level sequence,
instead choosing level sequences at random. Results are shown in
[3](#fig:seq){reference-type="ref+Label" reference="fig:seq"}. We find
that agents become competent over the first several training levels in
most environments, giving an illusion of meaningful progress. However,
test performance demonstrates that the agents have in fact learned
almost nothing about the underlying level distribution. We believe this
vast gap between train and test performance is worth highlighting. It
reveals a crucial hidden flaw in training on environments that follow a
fixed sequence of levels. These results emphasize the importance of both
training and evaluating with diverse environment distributions.

## 500 Level Generalization

Due to the high computational cost, it is impractical to regularly run
the experiments described in
[3.1](#sec:level_gen){reference-type="ref+Label"
reference="sec:level_gen"}. To benchmark generalization, we recommend
training on 500 levels from each environment and testing on held out
levels, as in [@coinrun]. We choose this training set size to be near
the region where generalization begins to take effect, as seen in
[2](#fig:gen_all){reference-type="ref+Label" reference="fig:gen_all"}.
At test time, we measure agents' zero-shot performance averaged over
unseen levels. When evaluating generalization, we do not explicitly
restrict the duration of training, though in practice we still train for
200M timesteps.

Baseline results are shown in
[4](#fig:gen500){reference-type="ref+Label" reference="fig:gen500"}. We
see a high amount of overfitting in most environments. In some
environments, the generalization gap is relatively small only because
both training and test performance are poor, as discussed in
[3.1](#sec:level_gen){reference-type="ref+Label"
reference="sec:level_gen"}. In any case, we expect to see significant
improvement on test performance as we develop agents more capable of
generalization.

# Scaling Model Size {#sec:network_size}

We now investigate how scaling model size impacts both sample efficiency
and generalization in RL. We conduct these experiments to demonstrate
the usefulness of Procgen Benchmark metrics, and because this is a
compelling topic in its own right. We follow the experimental protocols
described in [2.2](#sec:protocols){reference-type="ref+Label"
reference="sec:protocols"}, evaluating the performance of 4 different
models on both sample efficiency and generalization.

<figure id="fig:arch_cmp">
<figure>
<embed src="figures/arch_cmp.pdf" />
</figure>
<figure>
<embed src="figures/gen500width.pdf" />
</figure>
<figcaption>Performance of different model sizes, measuring both sample
efficiency (left) and generalization (right). The mean and standard
deviation is shown across 3 seeds.</figcaption>
</figure>

The first 3 models use the convolutional architecture found in IMPALA
[@impala] with the number of convolutional channels at each layer scaled
by $1$, $2$ or $4$. Note that scaling the number of channels by $k$
results in scaling the total parameter count by approximately $k^2$. The
final model uses the smaller and more basic convolutional architecture
found in [@dqn_2], which we call Nature-CNN. We include this
architecture as it is often used to train agents in the ALE.

We train the Nature-CNN model with the same learning rate as the
smallest IMPALA model. When we scale the number of IMPALA channels by
$k$, we also scale the learning rate by $\frac{1}{\sqrt k}$ to match the
scaling of the weights, initialized with the method from [@glorot]. The
learning rate is the only hyperparameter we vary between architectures.
We performed sweeps over other hyperparameters, including the batch size
and the number of epochs per rollout, and we found no other obvious
gains.

Results are shown in [5](#fig:arch_cmp){reference-type="ref+Label"
reference="fig:arch_cmp"}. We find that larger architectures
significantly improve both sample efficiency and generalization. It is
notable that the small Nature-CNN model almost completely fails to
train. These results align with the results from [@coinrun], and we now
establish that this trend holds across many diverse environments.
Although larger models offer fairly consistent improvements, we note
that some environments benefit from the larger models to a greater
extent. See [14](#appendix:arch_cmp){reference-type="ref+Label"
reference="appendix:arch_cmp"} for detailed training curves from each
environment.

# Comparing Algorithms {#sec:rainbow}

![A comparison between Rainbow and PPO. In both cases, we train and test
on the full distribution of levels from each environment. The mean and
standard deviation is shown across 3
seeds.](figures/dqn.pdf){#fig:rainbow width=".9 \\textwidth"}

We next compare our implementation of PPO to our implementation of
Rainbow [@rainbow] on Procgen Benchmark. We evaluate sample efficiency,
training and testing on the full distribution of levels in each
environment. As with PPO, we train Rainbow agents using the IMPALA
convolutional architecture, collecting experience from 64 parallel
environment copies into a single replay buffer. We first experimented
with the default Rainbow hyperparameters (with an appropriate choice for
distributional min/max values), but we found that agents struggled to
learn any non-trivial behaviour. We hypothesize that the diversity of
our environments can lead to high variance gradients that promote
instability. We therefore reduced gradient variance by running the
algorithm on 8 parallel workers, using shared model parameters and
averaging gradients between workers. This greatly improved performance.

To improve wall-clock time for Rainbow, we also increased the batch size
and decreased the update frequency each by a factor of 16, while
increasing the learning rate by a factor of 4. While this change
significantly reduced wall-clock training time, it did not adversely
impact performance. We confirmed that the new learning rate was roughly
optimal by sweeping over nearby learning rates. See
[11](#appendix:hyperparameters){reference-type="ref+Label"
reference="appendix:hyperparameters"} for a full list of Rainbow
hyperparameters.

Results are shown in [6](#fig:rainbow){reference-type="ref+Label"
reference="fig:rainbow"}. PPO performs much more consistently across the
benchmark, though Rainbow offers a significant improvement in several
environments. We're not presently able to diagnose the instability that
leads to Rainbow's low performance in some environments, though we
consider this an interesting avenue for further research.

# Related Work

Many recent RL benchmarks grapple with generalization in different ways.
The Sonic benchmark [@gottalearnfast] was designed to measure
generalization in RL by separating levels of the
$\textit{Sonic the Hedgehog}^\text{TM}$ video game into training and
test sets. However, RL agents struggled to generalize from the few
available training levels, and progress was hard to measure. The CoinRun
environment [@coinrun] addressed this concern by procedurally generating
large training and test sets to better measure generalization. CoinRun
serves as the inaugural environment in Procgen Benchmark.

The General Video Game AI (GVG-AI) framework [@gvgai] has also
encouraged the use of procedural generation in deep RL. Using 4
procedurally generated environments based on classic video games,
[@illuminating_gen] measured generalization across different level
distributions, finding that agents strongly overfit to their particular
training set. Environments in Procgen Benchmark are designed in a
similar spirit, with two of the environments (Miner and Leaper) drawing
direct inspiration from this work.

The Obstacle Tower environment [@obstacle] attempts to measure
generalization in vision, control, and planning using a 3D, 3rd person,
procedurally generated environment. Success requires agents to solve
both low-level control and high-level planning problems. While studying
generalization in a single complex environment offers certain
advantages, we opted to design many heterogeneous environments for
Procgen Benchmark.

bsuite [@osband2019bsuite] is a set of simple environments designed to
serve as "an MNIST for reinforcement learning." Each environment targets
a small number of core RL capabilities, including the core capability of
generalization. bsuite includes a single environment that requires
visual generalization in the form of an MNIST contextual bandit, whereas
visual generalization is a primary source of difficulty across all
Procgen environments.

Safety Gym [@safetygym] provides a suite of benchmark environments
designed for studying safe exploration and constrained RL. While
generalization is not an explicit focus of this benchmark, all Safety
Gym environments perform extensive randomization to prevent agents from
overfitting to specific environment layouts. In doing so, these
environments enforce a need for generalization.

The Animal-AI Environment [@animalai] uses tasks inspired by the animal
cognition literature to evaluate agent intelligence. Since these tests
are not encountered during training, high performance depends on
generalizing well from the specific training configurations. The use of
a single unified environment makes the prospect of generalization
significantly more plausible.

Meta-World [@metaworld] proposes several meta-learning benchmarks, using
up to 50 unique continuous control environments for training and
testing. As with the Animal-AI Environment, the shared physics and
mechanics between train and test environments gives rise to the
plausible expectation of generalization, even when the details of the
test task are novel.

# Conclusion

Training agents capable of generalizing across environments remains one
of the greatest challenges in reinforcement learning. We've designed
Procgen Benchmark to help the community to contend with this challenge.
The intrinsic diversity within level distributions makes this benchmark
ideal for evaluating both generalization and sample efficiency in RL. We
expect many insights gleaned from this benchmark to apply in more
complex settings, and we look forward to leveraging these environments
to design more capable and efficient algorithms.

# Environment Descriptions {#appendix:env_disc}

In all environments, procedural generation controls the selection of
game assets and backgrounds, though some environments include a more
diverse pool of assets and backgrounds than others. When procedural
generation must place entities, it generally samples from the uniform
distribution over valid locations, occasionally subject to game-specific
constraints. Several environments use cellular automata
[@johnson2010cellular] to generate diverse level layouts.

## CoinRun

A simple platformer. The goal is to collect the coin at the far right of
the level, and the player spawns on the far left. The player must dodge
stationary saw obstacles, enemies that pace back and forth, and chasms
that lead to death. Note that while the previously released version of
CoinRun painted velocity information directly onto observations, the
current version does not. This makes the environment significantly more
difficult.

Procedural generation controls the number of platform sections, their
corresponding types, the location of crates, and the location and types
of obstacles.

## StarPilot

A simple side scrolling shooter game. All enemies fire projectiles that
directly target the player, so an inability to dodge quickly leads to
the player's demise. There are fast and slow enemies, stationary turrets
with high health, clouds which obscure player vision, and impassable
meteors.

Procedural generation controls the spawn timing of all enemies and
obstacles, along with their corresponding types.

## CaveFlyer

The player controlling a starship must navigate a network of caves to
reach the goal (a friendly starship). Player movement mimics the Atari
game "Asteroids": the ship can rotate and travel forward or backward
along the current axis. The majority of the reward comes from
successfully reaching the goal, though additional reward can be
collected by destroying target objects along the way with the ship's
lasers. There are stationary and moving lethal obstacles throughout the
level.

Procedural generation controls the level layout via cellular automata,
as well as the configuration of all enemies, targets, obstacles, and the
goal.

## Dodgeball

Loosely inspired by the Atari game "Berzerk". The player spawns in a
room with walls and enemies. Touching a wall loses the game and ends the
episode. The player moves relatively slowly and can navigate throughout
the room. There are enemies which also move slowly and which will
occasionally throw balls at the player. The player can also throw balls,
but only in the direction they are facing. If all enemies are hit, the
player can move to the unlocked platform and earn a significant level
completion bonus.

Procedural generation controls the level layout by recursively
generating room-like structures. It also controls the quantity and
configuration of enemies.

## FruitBot

A scrolling game where the player controls a robot that must navigate
between gaps in walls and collect fruit along the way. The player
receives a positive reward for collecting a piece of fruit, and a larger
negative reward for mistakenly collecting a non-fruit object. On
expectation, half of the spawned objects are fruit (positive reward) and
half are non-fruit (negative reward). The player receives a large reward
if they reach the end of the level. Occasionally the player must use a
key to unlock gates which block the way.

Procedural generation controls the level layout by sequentially
generating barriers with randomly-sized gaps. It also controls the
quantity and configuration of fruit and non-fruit objects, as well as
the placement of gates.

## Chaser

Inspired by the Atari game "MsPacman". The player must collect all the
green orbs in the level. 3 large stars spawn that will make enemies
vulnerable for a short time when collected. A collision with an enemy
that isn't vulnerable results in the player's death. When a vulnerable
enemy is eaten, an egg spawns somewhere on the map that will hatch into
a new enemy after a short time, keeping the total number of enemies
constant. The player receives a small reward for collecting each orb and
a large reward for completing the level.

Procedural generation controls the level layout by generating mazes
using Kruskal's algorithm [@kruskal], and then removing walls until no
dead-ends remain. The large stars are constrained to spawn in different
quadrants. Initial enemy spawn locations are randomly selected.

## Miner

Inspired by the classic game "BoulderDash". The player, a robot, can dig
through dirt to move throughout the world. The world has gravity, and
dirt supports boulders and diamonds. Boulders and diamonds will fall
through free space and roll off each other. If a boulder or a diamond
falls on the player, the game is over. The goal is to collect all the
diamonds in the level and then proceed through the exit. The player
receives a small reward for collecting a diamond and a larger reward for
completing the level.

Procedural generation controls the position of all boulders, diamonds,
and the exit. No objects may spawn adjacent to the player. An
approximately fixed quantity of boulders and diamonds spawn in each
level.

## Jumper

A platformer with an open world layout. The player, a bunny, must
navigate through the world to find the carrot. It might be necessary to
ascend or descend the level to do so. The player is capable of "double
jumping", allowing it to navigate tricky layouts and reach high
platforms. There are spike obstacles which will destroy the player on
contact. The screen includes a compass which displays direction and
distance to the carrot. The only reward in the game comes from collect
the carrot, at which point the episode ends.

Procedural generation controls the level layout via cellular automata,
which is seeded with a maze-like structure. Long flat vertical edges are
intentionally perturbed to avoid unsolvable levels, as the player can
take advantage of irregular ledges on vertical walls. Obstacles cannot
spawn adjacent to each other, as this could create impassable
configurations.

## Leaper

Inspired by the classic game "Frogger". The player must cross several
lanes to reach the finish line and earn a reward. The first group of
lanes contains cars which must be avoided. The second group of lanes
contains logs on a river. The player must hop from log to log to cross
the river. If the player falls in the river, the episode ends.

Procedural generation controls the number of lanes of both roads and
water, with these choices being positively correlated. It also controls
the spawn timing of all logs and cars.

## Maze

The player, a mouse, must navigate a maze to find the sole piece of
cheese and earn a reward. The player may move up, down, left or right to
navigate the maze.

Procedural generation controls the level layout by generating mazes
using Kruskal's algorithm [@kruskal], uniformly ranging in size from 3x3
to 25x25.

## BigFish

The player starts as a small fish and becomes bigger by eating other
fish. The player may only eat fish smaller than itself, as determined
solely by width. If the player comes in contact with a larger fish, the
player is eaten and the episode ends. The player receives a small reward
for eating a smaller fish and a large reward for becoming bigger than
all other fish, at which point the episode ends.

Procedural generation controls the spawn timing and position of all
fish.

## Heist

The player must steal the gem hidden behind a network of locks. Each
lock comes in one of three colors, and the necessary keys to open these
locks are scattered throughout the level. The level layout takes the
form of a maze. Once the player collects a key of a certain color, the
player may open the lock of that color. All keys in the player's
possession are shown in the top right corner of the screen.

Procedural generation controls the level layout by generating mazes
using Kruskal's algorithm [@kruskal]. Locks and keys are randomly
placed, subject to solvability constraints.

## Climber

A simple platformer. The player must climb a sequence of platforms,
collecting stars along the way. A small reward is given for collecting a
star, and a larger reward is given for collecting all stars in a level.
If all stars are collected, the episode ends. There are lethal flying
monsters scattered throughout the level.

Procedural generation controls the level layout by sequentially
generating reachable platforms. Enemies and stars spawn near each
platform with fixed probabilities, except when spawning an enemy would
lead to an unsolvable configuration. The final platform always contains
a star.

## Plunder

The player must destroy enemy pirate ships by firing cannonballs from
its own ship at the bottom of the screen. An on-screen timer slowly
counts down. If this timer runs out, the episode ends. Whenever the
player fires, the timer skips forward a few steps, encouraging the
player to conserve ammunition. The player should also avoid hitting
friendly ships. The player receives a positive reward for hitting an
enemy ship and a large timer penalty for hitting a friendly ship. A
target in the bottom left corner identifies the color of the enemy ships
to target. Wooden obstacles capable of blocking the player's line of
sight may exist.

Procedural generation controls the selection of friendly and enemy ship
types, as well as the spawn times and positions of all non-player ships.
It also controls the placement of wooden obstacles.

## Ninja

A simple platformer. The player, a ninja, must jump across narrow ledges
while avoiding bomb obstacles. The player can toss throwing stars at
several angles in order to clear bombs, if necessary. The player's jump
can be charged over several timesteps to increase its effect. The player
receives a reward for collecting the mushroom at the end of the level,
at which point the episode terminates.

Procedural generation controls the level layout by sequentially
generating reachable platforms, with the possibility of superfluous
platform generation. Bombs are occasionally randomly placed near
platforms.

## Bossfight

The player controls a small starship and must destroy a much bigger boss
starship. The boss randomly selects from a set of possible attacks when
engaging the player. The player must dodge the incoming projectiles or
be destroyed. The player can also use randomly scattered meteors for
cover. After a set timeout, the boss becomes vulnerable and its shields
go down. At this point, the players projectile attacks will damage the
boss. Once the boss receives a certain amount of damage, the player
receives a reward, and the boss re-raises its shields. If the player
damages the boss several times in this way, the boss is destroyed, the
player receives a large reward, and the episode ends.

Procedural generation controls certain game constants, including the
boss health and the number of rounds in a level. It also selects the
configuration of meteors in the level, and the attack pattern sequence
the boss will follow.

# Core Capabilities in RL

To better understand the strengths and limitations of current RL
algorithms, it is valuable to have environments which isolate critical
axes of performance. [@osband2019bsuite] recently proposed seven core RL
capabilities to profile with environments in bsuite. We focus our
attention on three of these core capabilities: generalization,
exploration, and memory. Among these, Procgen Benchmark contributes most
directly to the evaluation of generalization, as we have already
discussed at length. In this section, we describe how Procgen
environments can also shed light on the core capabilities of exploration
and memory.

## Evaluating Exploration {#appendix:exploration}

The trade off between exploration and exploitation has long been
recognized as one of the principal challenges in reinforcement learning.
Although exploration plays some role in every environment, the
difficulty of the exploration problem can vary drastically. In many
environments, the ability to adequately explore becomes an overwhelming
bottleneck in agents' training. With Procgen environments, we strive to
be deliberate in our consideration of exploration.

The generalization curves in
[2](#fig:gen_all){reference-type="ref+Label" reference="fig:gen_all"}
show that training performance often increases with the size of the
training set. This reveals an interesting phenomenon: exploration can
become less of a bottleneck in the presence of greater diversity. On the
other hand, when the training set is restricted and diversity is
removed, an otherwise tractable environment can become intractable due
to exploration. By taking this to the extreme and restricting training
to a single high difficulty level, 8 of the Procgen environments can be
made into highly challenging exploration tasks. In doing so, these
environments come to resemble traditional hard exploration environments,
like the infamous Atari game Montezuma's Revenge. We note that
generalization is not measured in this setting; the focus is solely on
the agent's ability to explore.

The 8 environments that specifically support the evaluation of
exploration are CoinRun, CaveFlyer, Leaper, Jumper, Maze, Heist,
Climber, and Ninja. For each environment, we handpick a level seed that
presents a significant exploration challenge. Instruction for training
on these specific seeds can be found at
<https://github.com/openai/train-procgen>. On these levels, a random
agent is extraordinarily unlikely to encounter any reward. For this
reason, our baseline PPO implementation completely fails to train,
achieving a mean return of 0 in all environments after 200M timesteps of
training.

## Evaluating Memory {#appendix:memory}

The extent to which agents must attend to the past varies greatly by
environment. In environments in the ALE, memory beyond a small frame
stack is not generally required to achieve optimal performance. In more
general settings and in more complex environments, we expect memory to
become increasingly relevant.

By default, Procgen environments require little to no use of memory, and
non-recurrent policies achieve approximately the same level of
performance as recurrent policies. We designed environments in this way
to better isolate the challenges in RL. However, 6 of the 16 Procgen
environments support variants that do require memory. These variants
remove linearity constraints from level generation and increase the
impact of partial observability. By introducing a dependence on memory,
these environments become dramatically more difficult.

The 6 environments that specifically support the evaluation of memory
are CoinRun, CaveFlyer, Dodgeball, Miner, Jumper, Maze, and Heist. In
this setting, we modify the environments as follows. In all environments
we increase the world size. In Caveflyer and Jumper, we remove logic in
level generation that prunes away paths which do not lead to the goal.
In Dodgeball, Miner, Maze, and Heist, we make the environments partially
observable by restricting observations to a small patch of space
surrounding the agent. We note that Caveflyer and Jumper were already
partially observable. With these changes, agents can reliably solve
levels only by utilizing memory. Instructions for training environments
in memory mode can be found at
<https://github.com/openai/train-procgen>.

# Normalization Constants {#appendix:norm_constants}

$R_{min}$ is computed by training a policy with masked out observations.
This demonstrates what score is trivially achievable in each
environment. $R_{max}$ is computed in several different ways.

For CoinRun, Dodgeball, Miner, Jumper, Leaper, Maze, BigFish, Heist,
Plunder, Ninja, and Bossfight, the maximal theoretical and practical
reward is trivial to compute.

For CaveFlyer, Chaser, and Climber, we empirically determine $R_{max}$
by generating many levels and computing the average max achievable
reward.

For StarPilot and FruitBot, the max practical reward is not obvious,
even though it is easy to establish a theoretical bound. We choose to
define $R_{max}$ in these environments as the score PPO achieves after 8
billion timesteps when trained at an 8x larger batch size than our
default hyperparameters. On observing these policies, we find them very
close to optimal.

::: center
+-------------+-----------------------+-----------------------+
|             | Hard                  | Easy                  |
+:===========:+:=========:+:=========:+:=========:+:=========:+
| Environment | $R_{min}$ | $R_{max}$ | $R_{min}$ | $R_{max}$ |
+-------------+-----------+-----------+-----------+-----------+
| CoinRun     | 5         | 10        | 5         | 10        |
+-------------+-----------+-----------+-----------+-----------+
| StarPilot   | 1.5       | 35        | 2.5       | 64        |
+-------------+-----------+-----------+-----------+-----------+
| CaveFlyer   | 2         | 13.4      | 3.5       | 12        |
+-------------+-----------+-----------+-----------+-----------+
| Dodgeball   | 1.5       | 19        | 1.5       | 19        |
+-------------+-----------+-----------+-----------+-----------+
| FruitBot    | -.5       | 27.2      | -1.5      | 32.4      |
+-------------+-----------+-----------+-----------+-----------+
| Chaser      | .5        | 14.2      | .5        | 13        |
+-------------+-----------+-----------+-----------+-----------+
| Miner       | 1.5       | 20        | 1.5       | 13        |
+-------------+-----------+-----------+-----------+-----------+
| Jumper      | 1         | 10        | 3         | 10        |
+-------------+-----------+-----------+-----------+-----------+
| Leaper      | 1.5       | 10        | 3         | 10        |
+-------------+-----------+-----------+-----------+-----------+
| Maze        | 4         | 10        | 5         | 10        |
+-------------+-----------+-----------+-----------+-----------+
| BigFish     | 0         | 40        | 1         | 40        |
+-------------+-----------+-----------+-----------+-----------+
| Heist       | 2         | 10        | 3.5       | 10        |
+-------------+-----------+-----------+-----------+-----------+
| Climber     | 1         | 12.6      | 2         | 12.6      |
+-------------+-----------+-----------+-----------+-----------+
| Plunder     | 3         | 30        | 4.5       | 30        |
+-------------+-----------+-----------+-----------+-----------+
| Ninja       | 2         | 10        | 3.5       | 10        |
+-------------+-----------+-----------+-----------+-----------+
| BossFight   | .5        | 13        | .5        | 13        |
+-------------+-----------+-----------+-----------+-----------+
:::

# Hyperparameters {#appendix:hyperparameters}

We use the Adam optimizer [@kingma2014adam] in all experiments.

:::::: center
::::: small
:::: sc
::: {#ppo-table}
  Env. Distribution Mode           Hard         Easy
  ---------------------------- ------------ ------------
  $\gamma$                         .999         .999
  $\lambda$                        .95          .95
  \# timesteps per rollout         256          256
  Epochs per rollout                3            3
  \# minibatches per epoch          8            8
  Entropy bonus ($k_H$)            .01          .01
  PPO clip range                    .2           .2
  Reward Normalization?            Yes          Yes
  Learning rate                 5 × 10^−4^   5 × 10^−4^
  \# workers                        4            1
  \# environments per worker        64           64
  Total timesteps                  200M         25M
  LSTM?                             No           No
  Frame Stack?                      No           No

  : PPO Hyperparameters
:::
::::
:::::
::::::

:::::: center
::::: small
:::: sc
::: {#rainbow-table}
  Env. Distribution Mode:                      Hard
  ------------------------------------- ------------------
  $\gamma$                                     .99
  Learning rate                            2.5 × 10^−4^
  \# workers                                    8
  \# environments per worker                    64
  \# env. steps per update per worker           64
  Batch size per worker                        512
  Reward Clipping?                              No
  Distributional min/max values          \[0, $R_{max}$\]
  Total timesteps                              200M
  LSTM?                                         No
  Frame Stack?                                  No

  : Rainbow Hyperparameters
:::
::::
:::::
::::::

# Test Performance for All Training Sets {#appendix:gen_test_curves}

<figure data-latex-placement="h">
<embed src="figures/gen_all_test.pdf" />
<figcaption>Test performance of agents trained on different sets of
levels. All agents are evaluated on the full distribution of levels from
each environment.</figcaption>
</figure>

# Arcade Learning Environment Performance {#appendix:atari}

<figure data-latex-placement="h">
<embed src="figures/atari_std.pdf" />
<figcaption>Performance of our implementation of PPO on the
ALE.</figcaption>
</figure>

In these ALE experiments, we use a frame stack of 4 and we do not use
sticky actions [@machado18arcade]. Note that although we render Procgen
environments at 64x64 pixels, they can easily be rendered at 84x84
pixels to match the ALE standard, if desired.

# Training Curves by Architecture {#appendix:arch_cmp}

<figure id="fig:atari" data-latex-placement="h">
<embed src="figures/arch_cmp_all.pdf" />
<figcaption>Performance of agents using each different architecture in
each environment, trained and evaluated on the full distribution of
levels.</figcaption>
</figure>

<figure data-latex-placement="h">
<embed src="figures/gen500width_all.pdf" />
<figcaption>Performance of agents using each different architecture in
each environment, trained on 500 levels and evaluated on held out
levels. Light dashed lines denote training curves and dark solid lines
denote test curves.</figcaption>
</figure>

# Frame Stack vs. LSTM {#appendix:frame_stack}

<figure data-latex-placement="h">
<embed src="figures/fs_lstm.pdf" />
<figcaption>Comparison of our baseline to agents that use either frame
stack or a recurrent architecture.</figcaption>
</figure>

For simplicity, our baseline experiments forgo the use of frame stack by
default. This limits agents to processing information from only the
single current frame. We compare this baseline to agents that use a
frame stack of 4. We also compare both methods to agents using an LSTM
[@lstm] on top of the convolutional network.

In general, we find these methods to be fairly comparable. In the Jumper
environment, the LSTM agents outperform others, perhaps as the ability
to perform non-trivial temporally extended navigation is helpful. In
other environments like Leaper and Ninja, our LSTM baseline is notably
unstable. In most environments, frame stack agents perform similarly to
baseline agents, though in a few environments the difference is
noticeable.

# Easy Difficulty Baseline Results {#appendix:easy}

<figure data-latex-placement="h">
<embed src="figures/easy.pdf" />
<figcaption>Performance of agents on easy difficulty environments,
trained and evaluated on the full distribution of levels.</figcaption>
</figure>

<figure data-latex-placement="h">
<embed src="figures/easy_gen.pdf" />
<figcaption>Performance of agents on easy difficulty environments,
trained on 200 levels and evaluated on the full distribution of
levels.</figcaption>
</figure>

[^1]: Although the Chaser environment is deterministic, the enemy AI
    will make pseudorandom decisions conditioned on the level seed.
