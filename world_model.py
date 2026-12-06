"""Deterministic world model for SimPLe on Pong.

Given the last 4 frames and an action, the model predicts the next frame and the
reward obtained. Layer sizes follow Appendix C of the paper (docs/paper.md) and the
wiring follows Fig 2. In Colab, paste this file into one cell above the unit tests.

Data flow, with spatial size in brackets:

    stack (B, 4, 3, 105, 80)
      -> flatten to 12 channels -> input dense                 [105x80]
      -> downscale 1-6                                         [53x40 ... 2x2]
      -> middle convolutions                                   [2x2]
      -> upscale 1-6, each with a skip and the action          [4x3 ... 105x80]
      -> output dense -> frame logits (B, 256, 3, 105, 80)
    bottleneck + final decoder features -> reward logits (B, 3)
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WorldModelConfig:
    """Model settings. Defaults are the values in SPEC.md (Appendix C of the paper)."""
    # Shape of the data. Use from_env() to read these from the real environment.
    n_actions: int = 6
    frame_stack: int = 4
    frame_channels: int = 3
    frame_height: int = 105
    frame_width: int = 80

    # Number of outputs of each layer
    input_width: int = 96
    down_widths: tuple = (192, 384, 768, 768, 768, 768)
    middle_width: int = 768
    n_middle_layers: int = 2
    up_widths: tuple = (768, 768, 768, 384, 192, 96)
    action_embedding: int = 768
    reward_hidden: int = 128
    reward_classes: int = 3           # rewards are one of {-1, 0, +1}
    pixel_values: int = 256           # output is a 256-way softmax per colour channel (Fig 2)

    dropout: float = 0.15             # App C

    def __post_init__(self):
        # A residual connection adds two tensors, so each upscale output must have the
        # same width as the downscale output it is connected to.
        skip_widths = self.skip_widths
        assert len(self.up_widths) == len(skip_widths), "need one upscale layer per skip"
        assert tuple(self.up_widths) == skip_widths, \
            f"upscale widths {self.up_widths} must match skip widths {skip_widths}"

    @property
    def skip_widths(self) -> tuple:
        """Width of the skip entering each upscale layer, deepest first."""
        return tuple(reversed((self.input_width,) + tuple(self.down_widths[:-1])))

    @classmethod
    def from_env(cls, env, **overrides):
        """Reads the data shape from `make_env(cfg, stack=True)`, so that a change to
        EnvConfig reaches the model. `overrides` sets any other field."""
        k, c, h, w = env.observation_space.shape
        return cls(n_actions=env.action_space.n, frame_stack=k, frame_channels=c,
                   frame_height=h, frame_width=w, **overrides)


class LayerNorm2d(nn.Module):
    """Layer normalization over the channels of each pixel of a (B, C, H, W) tensor.

    nn.LayerNorm normalizes the last dimension, so the channels are moved there and back.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DownBlock(nn.Module):
    """One downscale layer: halves the spatial size, rounding up.

    App C: convolutions are preceded by dropout and followed by layer normalization.
    """

    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        self.norm = LayerNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fig 2 rounds odd sizes up (105 -> 53), but kernel 4, stride 2, padding 1 rounds
        # down (105 -> 52). Padding odd sizes to even first gives the sizes in the figure.
        h, w = x.shape[-2:]
        x = F.pad(self.dropout(x), (0, w % 2, 0, h % 2))
        return self.norm(F.relu(self.conv(x)))


class MiddleBlock(nn.Module):
    """One middle layer: keeps the spatial size. Dropout and norm as in DownBlock (App C)."""

    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.norm = LayerNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(F.relu(self.conv(self.dropout(x))))


class UpBlock(nn.Module):
    """One upscale layer: doubles the spatial size, adds the skip, applies the action."""

    def __init__(self, in_channels: int, out_channels: int, action_embedding: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        self.norm = LayerNorm2d(out_channels)
        # The embedding has one size but decoder layers have several widths (768 to 96),
        # so each layer learns its own projection of the embedding.
        self.action_projection = nn.Linear(action_embedding, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, action_embedding: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.deconv(self.dropout(x)))

        # Doubling can overshoot because the encoder rounded odd sizes up (2 -> 4 where
        # the skip has size 3), so crop to the skip before adding (App C residuals).
        h, w = skip.shape[-2:]
        x = self.norm(x[..., :h, :w] + skip)

        # Fig 2: the output of each decoder layer is multiplied by the embedded action.
        # The projection has shape (B, C), so add dimensions to multiply each channel.
        return x * self.action_projection(action_embedding)[:, :, None, None]


class RewardHead(nn.Module):
    """Predicts the reward class from the bottleneck and the final decoder features.

    Fig 2 connects both to Predicted Reward. The spatial mean of each makes one vector
    per example, whatever the frame size.
    """

    def __init__(self, bottleneck_channels: int, decoder_channels: int, hidden: int, n_classes: int):
        super().__init__()
        self.hidden = nn.Linear(bottleneck_channels + decoder_channels, hidden)
        self.output = nn.Linear(hidden, n_classes)

    def forward(self, bottleneck: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([bottleneck.mean(dim=(2, 3)), decoder.mean(dim=(2, 3))], dim=1)
        return self.output(F.relu(self.hidden(pooled)))


class WorldModel(nn.Module):
    """Predicts the next frame and reward from 4 frames and an action.

    forward() returns logits rather than the softmax outputs named in App C, because
    F.cross_entropy applies the softmax itself. Use torch.softmax or argmax on the
    logits to get predictions.
    """

    def __init__(self, cfg: WorldModelConfig = None):
        super().__init__()
        self.cfg = cfg = cfg or WorldModelConfig()

        # "Dense" here means per pixel, which is what a 1x1 convolution computes.
        input_channels = cfg.frame_stack * cfg.frame_channels
        self.input_dense = nn.Conv2d(input_channels, cfg.input_width, kernel_size=1)

        down_inputs = (cfg.input_width,) + tuple(cfg.down_widths[:-1])
        self.down_blocks = nn.ModuleList(
            DownBlock(i, o, cfg.dropout) for i, o in zip(down_inputs, cfg.down_widths)
        )
        self.middle_blocks = nn.ModuleList(
            MiddleBlock(cfg.middle_width, cfg.dropout) for _ in range(cfg.n_middle_layers)
        )

        # §4: actions are one-hot encoded and embedded. An embedding table is the same
        # as a dense layer without bias applied to the one-hot vector.
        self.action_embedding = nn.Embedding(cfg.n_actions, cfg.action_embedding)

        up_inputs = (cfg.middle_width,) + tuple(cfg.up_widths[:-1])
        self.up_blocks = nn.ModuleList(
            UpBlock(i, o, cfg.action_embedding, cfg.dropout) for i, o in zip(up_inputs, cfg.up_widths)
        )

        self.output_dense = nn.Conv2d(
            cfg.up_widths[-1], cfg.frame_channels * cfg.pixel_values, kernel_size=1
        )
        self.reward_head = RewardHead(
            cfg.down_widths[-1], cfg.up_widths[-1], cfg.reward_hidden, cfg.reward_classes
        )

    def encode(self, x: torch.Tensor) -> list:
        """Returns the output of every encoder layer, shallowest first.

        Index 0 is the input dense layer. The last entry is the bottleneck, and the
        others become the skips. Upscale i is connected to entry 6 - i (Fig 2).
        """
        outputs = [F.relu(self.input_dense(x))]
        for block in self.down_blocks:
            outputs.append(block(outputs[-1]))
        return outputs

    def forward(self, stack: torch.Tensor, action: torch.Tensor) -> tuple:
        """
        stack:  (B, k, C, H, W) float in [0, 1], as returned by to_torch
        action: (B,) integer action indices

        Returns (frame_logits, reward_logits):
            frame_logits:  (B, 256, C, H, W), one 256-way distribution per pixel and
                           channel, with classes in dimension 1 as cross_entropy expects
            reward_logits: (B, 3), classes in the order -1, 0, +1
        """
        # Stack the frames along the channel dimension: (B, k, C, H, W) -> (B, k*C, H, W)
        x = stack.flatten(start_dim=1, end_dim=2)

        *skips, bottleneck = self.encode(x)

        x = bottleneck
        for block in self.middle_blocks:
            x = block(x)

        embedded_action = self.action_embedding(action)
        for block, skip in zip(self.up_blocks, reversed(skips)):
            x = block(x, skip, embedded_action)

        reward_logits = self.reward_head(bottleneck, x)

        # (B, C*256, H, W) -> (B, 256, C, H, W)
        b, _, h, w = x.shape
        frame_logits = self.output_dense(x).view(
            b, self.cfg.pixel_values, self.cfg.frame_channels, h, w
        )
        return frame_logits, reward_logits
