"""Unit tests for the world model. In Colab, paste this into a cell below the model.

Everything uses synthetic tensors shaped like `to_torch(buffer.sample_batch(...))`, so
these tests need only PyTorch: no Atari environment and no collected data.
"""

import time
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from world_model import DownBlock, LayerNorm2d, MiddleBlock, UpBlock, WorldModel, WorldModelConfig
except ImportError:
    pass  # In Colab these are already defined by the model cell.


# Full-size frames, narrow layers: fast on a CPU but with the same structure as the real model.
NARROW_CFG = WorldModelConfig(
    input_width=8,
    down_widths=(8, 16, 16, 16, 16, 16),
    middle_width=16,
    up_widths=(16, 16, 16, 16, 8, 8),
    action_embedding=16,
    reward_hidden=16,
)


def fake_batch(cfg: WorldModelConfig, batch_size: int = 2):
    """Random inputs with the same shapes and types as the replay buffer's batches."""
    stack = torch.rand(batch_size, cfg.frame_stack, cfg.frame_channels, cfg.frame_height, cfg.frame_width)
    action = torch.randint(cfg.n_actions, (batch_size,))
    return stack, action


def fake_targets(cfg: WorldModelConfig, batch_size: int = 2):
    """Random targets: integer pixel values and reward classes."""
    frames = torch.randint(cfg.pixel_values, (batch_size, cfg.frame_channels, cfg.frame_height, cfg.frame_width))
    rewards = torch.randint(cfg.reward_classes, (batch_size,))
    return frames, rewards


def prediction_loss(frame_logits, reward_logits, frames, rewards):
    """Plain cross-entropy for testing only. The training loss is not in the spec yet."""
    return F.cross_entropy(frame_logits, frames) + F.cross_entropy(reward_logits, rewards)


def expected_parameter_count(cfg: WorldModelConfig) -> int:
    """Counts parameters from the config alone, independently of the module code."""
    def conv(in_c, out_c, kernel):
        return in_c * out_c * kernel ** 2 + out_c

    def linear(in_f, out_f):
        return in_f * out_f + out_f

    def norm(c):
        return 2 * c  # one scale and one offset per channel

    total = conv(cfg.frame_stack * cfg.frame_channels, cfg.input_width, 1)
    down_inputs = (cfg.input_width,) + tuple(cfg.down_widths[:-1])
    total += sum(conv(i, o, 4) + norm(o) for i, o in zip(down_inputs, cfg.down_widths))
    total += cfg.n_middle_layers * (conv(cfg.middle_width, cfg.middle_width, 3) + norm(cfg.middle_width))
    total += cfg.n_actions * cfg.action_embedding
    up_inputs = (cfg.middle_width,) + tuple(cfg.up_widths[:-1])
    total += sum(conv(i, o, 4) + norm(o) + linear(cfg.action_embedding, o)
                 for i, o in zip(up_inputs, cfg.up_widths))
    total += conv(cfg.up_widths[-1], cfg.frame_channels * cfg.pixel_values, 1)
    total += linear(cfg.down_widths[-1] + cfg.up_widths[-1], cfg.reward_hidden)
    total += linear(cfg.reward_hidden, cfg.reward_classes)
    return total


class TestSpecConformance(unittest.TestCase):
    """The default model is the one described in SPEC.md."""

    def test_default_config_matches_spec_table(self):
        cfg = WorldModelConfig()
        self.assertEqual(cfg.input_width, 96)
        self.assertEqual(tuple(cfg.down_widths), (192, 384, 768, 768, 768, 768))
        self.assertEqual(cfg.action_embedding, 768)
        self.assertEqual(cfg.reward_hidden, 128)
        self.assertEqual(cfg.reward_classes, 3)
        self.assertEqual(cfg.middle_width, 768)
        self.assertEqual(cfg.n_middle_layers, 2)
        self.assertEqual(tuple(cfg.up_widths), (768, 768, 768, 384, 192, 96))
        self.assertEqual(cfg.frame_channels * cfg.pixel_values, 768)  # output frame dense
        self.assertEqual(cfg.dropout, 0.15)

    def test_every_convolution_has_dropout_and_layer_norm(self):
        model = WorldModel(NARROW_CFG)
        blocks = [m for m in model.modules() if isinstance(m, (DownBlock, MiddleBlock, UpBlock))]
        self.assertEqual(len(blocks), 6 + 2 + 6)
        for block in blocks:
            self.assertIsInstance(block.dropout, nn.Dropout)
            self.assertEqual(block.dropout.p, NARROW_CFG.dropout)
            self.assertIsInstance(block.norm, LayerNorm2d)
        self.assertEqual(sum(isinstance(m, nn.Dropout) for m in model.modules()), 14)
        self.assertEqual(sum(isinstance(m, LayerNorm2d) for m in model.modules()), 14)

    def test_convolution_kernels_and_strides(self):
        model = WorldModel(NARROW_CFG)
        for block in list(model.down_blocks):
            self.assertEqual((block.conv.kernel_size, block.conv.stride), ((4, 4), (2, 2)))
        for block in list(model.up_blocks):
            self.assertEqual((block.deconv.kernel_size, block.deconv.stride), ((4, 4), (2, 2)))
        for block in list(model.middle_blocks):
            self.assertEqual((block.conv.kernel_size, block.conv.stride), ((3, 3), (1, 1)))

    def test_encoder_spatial_sizes_match_figure_2(self):
        model = WorldModel(NARROW_CFG).eval()
        x = torch.rand(1, 12, 105, 80)
        sizes = [tuple(out.shape[-2:]) for out in model.encode(x)]
        self.assertEqual(sizes, [(105, 80), (53, 40), (27, 20), (14, 10), (7, 5), (4, 3), (2, 2)])

    def test_decoder_spatial_sizes_match_figure_2(self):
        model = WorldModel(NARROW_CFG).eval()
        sizes = []
        hooks = [b.register_forward_hook(lambda _m, _i, out: sizes.append(tuple(out.shape[-2:])))
                 for b in model.up_blocks]
        model(*fake_batch(NARROW_CFG))
        for hook in hooks:
            hook.remove()
        self.assertEqual(sizes, [(4, 3), (7, 5), (14, 10), (27, 20), (53, 40), (105, 80)])

    def test_parameter_count_matches_config(self):
        for cfg in (NARROW_CFG, WorldModelConfig()):
            model = WorldModel(cfg)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected_parameter_count(cfg))
        print(f"\nFull-width parameters: {expected_parameter_count(WorldModelConfig()):,}")

    def test_config_rejects_mismatched_skip_widths(self):
        with self.assertRaises(AssertionError):
            replace(NARROW_CFG, up_widths=(16, 16, 16, 16, 8, 16))


class TestSmoke(unittest.TestCase):
    """The model runs and produces outputs of the right shape."""

    def setUp(self):
        torch.manual_seed(0)

    def test_output_shapes(self):
        model = WorldModel(NARROW_CFG)
        for batch_size in (1, 2):
            frame_logits, reward_logits = model(*fake_batch(NARROW_CFG, batch_size))
            self.assertEqual(frame_logits.shape, (batch_size, 256, 3, 105, 80))
            self.assertEqual(reward_logits.shape, (batch_size, 3))

    def test_outputs_are_finite(self):
        frame_logits, reward_logits = WorldModel(NARROW_CFG)(*fake_batch(NARROW_CFG))
        self.assertTrue(torch.isfinite(frame_logits).all())
        self.assertTrue(torch.isfinite(reward_logits).all())

    def test_full_width_forward_and_backward(self):
        cfg = WorldModelConfig()
        model = WorldModel(cfg)
        frame_logits, reward_logits = model(*fake_batch(cfg))
        self.assertEqual(frame_logits.shape, (2, 256, 3, 105, 80))
        prediction_loss(frame_logits, reward_logits, *fake_targets(cfg)).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_from_env_reads_shapes(self):
        env = SimpleNamespace(
            observation_space=SimpleNamespace(shape=(4, 3, 105, 80)),
            action_space=SimpleNamespace(n=4),
        )
        cfg = WorldModelConfig.from_env(env, dropout=0.0)
        self.assertEqual(
            (cfg.frame_stack, cfg.frame_channels, cfg.frame_height, cfg.frame_width, cfg.n_actions),
            (4, 3, 105, 80, 4),
        )
        self.assertEqual(cfg.dropout, 0.0)


class TestBehaviour(unittest.TestCase):
    """Each part of the model is connected and does its job."""

    def setUp(self):
        torch.manual_seed(0)

    def test_every_parameter_receives_a_gradient(self):
        # A zero gradient means that part of the network is cut off, such as a dead skip.
        model = WorldModel(NARROW_CFG)
        batch = fake_batch(NARROW_CFG, 4)
        prediction_loss(*model(*batch), *fake_targets(NARROW_CFG, 4)).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_dropout_is_active_only_in_training(self):
        model = WorldModel(NARROW_CFG)
        batch = fake_batch(NARROW_CFG)
        model.eval()
        self.assertTrue(torch.equal(model(*batch)[0], model(*batch)[0]))
        model.train()
        self.assertFalse(torch.equal(model(*batch)[0], model(*batch)[0]))

    def test_action_changes_every_decoder_layer_and_both_outputs(self):
        model = WorldModel(NARROW_CFG).eval()
        stack, _ = fake_batch(NARROW_CFG, 1)
        layer_outputs = []
        hooks = [b.register_forward_hook(lambda _m, _i, out: layer_outputs.append(out))
                 for b in model.up_blocks]

        frames_a, rewards_a = model(stack, torch.tensor([0]))
        frames_b, rewards_b = model(stack, torch.tensor([1]))
        for hook in hooks:
            hook.remove()

        self.assertEqual(len(layer_outputs), 12)
        for out_a, out_b in zip(layer_outputs[:6], layer_outputs[6:]):
            self.assertFalse(torch.equal(out_a, out_b))
        self.assertFalse(torch.equal(frames_a, frames_b))
        self.assertFalse(torch.equal(rewards_a, rewards_b))

    def test_frame_order_matters(self):
        # If the frames were flattened along the wrong dimension, or averaged, swapping
        # the oldest and newest frames could leave the output unchanged.
        model = WorldModel(NARROW_CFG).eval()
        stack, action = fake_batch(NARROW_CFG, 1)
        swapped = stack.clone()
        swapped[:, [0, -1]] = stack[:, [-1, 0]]
        self.assertFalse(torch.equal(model(stack, action)[0], model(swapped, action)[0]))


def moving_square_batch(cfg: WorldModelConfig, n_positions: int = 4):
    """A batch that the model can only fit by using the frames, the action and the skips.

    A square sits in one of several places, and the action moves it in one of 6 ways.
    Every position is paired with every action, so identical stacks need different
    targets: a model that ignored the action could not fit this batch. The action also
    sets the reward class.

    Returns stack (float in [0, 1]), action, next_frame (integer pixels), reward class.
    """
    size, height, width = 10, cfg.frame_height, cfg.frame_width
    # (rows, columns) moved by each action. All six differ, so all six targets differ.
    moves = [(0, 0), (-8, 0), (8, 0), (0, -8), (0, 8), (8, 8)]
    positions = [(20 + 16 * i, 15 + 12 * i) for i in range(n_positions)]

    def draw(top, left):
        frame = torch.zeros(cfg.frame_channels, height, width, dtype=torch.long)
        frame[:, top:top + size, left:left + size] = 200
        return frame

    stacks, actions, next_frames, rewards = [], [], [], []
    for top, left in positions:
        for action, (down, right) in enumerate(moves):
            # The square drifted right before this step, so the frames are not identical.
            history = [draw(top, left - 2 * age) for age in reversed(range(cfg.frame_stack))]
            stacks.append(torch.stack(history).float() / 255.0)
            actions.append(action)
            next_frames.append(draw(top + down, left + right))
            rewards.append(action % cfg.reward_classes)
    return (torch.stack(stacks), torch.tensor(actions), torch.stack(next_frames), torch.tensor(rewards))


class TestOverfitting(unittest.TestCase):
    """The model can memorise a small synthetic batch, so it is able to learn."""

    STEPS = 400
    LEARNING_RATE = 2e-3

    def test_overfits_moving_square(self):
        torch.manual_seed(0)
        cfg = replace(NARROW_CFG, dropout=0.0)  # dropout would stop it fitting exactly
        model = WorldModel(cfg)
        stack, action, next_frame, reward = moving_square_batch(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.LEARNING_RATE)

        start = time.time()
        for step in range(self.STEPS):
            optimizer.zero_grad()
            loss = prediction_loss(*model(stack, action), next_frame, reward)
            loss.backward()
            optimizer.step()
        print(f"\nOverfit: {self.STEPS} steps, final loss {loss.item():.4f}, {time.time() - start:.0f}s")

        model.eval()
        with torch.no_grad():
            frame_logits, reward_logits = model(stack, action)
        pixel_accuracy = (frame_logits.argmax(dim=1) == next_frame).float().mean().item()
        reward_accuracy = (reward_logits.argmax(dim=1) == reward).float().mean().item()

        # Most pixels are black, so check the square itself as well as the whole frame.
        square = next_frame > 0
        square_accuracy = (frame_logits.argmax(dim=1)[square] == next_frame[square]).float().mean().item()
        print(f"Pixel accuracy {pixel_accuracy:.4f}, square {square_accuracy:.4f}, reward {reward_accuracy:.2f}")

        self.assertLess(loss.item(), 0.05)
        self.assertGreater(pixel_accuracy, 0.99)
        self.assertGreater(square_accuracy, 0.99)
        self.assertEqual(reward_accuracy, 1.0)

    def test_batch_cannot_be_fit_without_the_action(self):
        # Guards the test above: identical stacks must really have different targets.
        stack, action, next_frame, _ = moving_square_batch(NARROW_CFG)
        same_stack = (stack[0] == stack[1]).all() and action[0] != action[1]
        self.assertTrue(same_stack)
        self.assertFalse(torch.equal(next_frame[0], next_frame[1]))


if __name__ == "__main__":
    # exit=False keeps a notebook kernel alive, and argv stops unittest reading Jupyter's
    # own arguments. Locally, use `test_world_model.py -v` for verbose output.
    import sys
    argv = sys.argv if sys.argv[0].endswith("test_world_model.py") else ["ignored"]
    unittest.main(argv=argv, exit=False)
