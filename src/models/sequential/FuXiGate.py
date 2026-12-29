# -*- coding: UTF-8 -*-

"""FuXiGate: optional adaptive channel gating on top of the local FuXi baseline.

The gate reweights the position / time / semantic channels per history token.
Its weights and bias are zero-initialized, so at initialization Gate ON is
equivalent to the baseline FuXi (identity mapping) and consumes no extra RNG.
Controlled by --channel_gate 1 (on) / 0 (off, plain FuXi).

Reference: FuXi-alpha, arXiv:2502.03036; adaptive channel gate added in this
course reproduction on top of the ReChorus dense-tensor FuXi implementation.
"""

import torch
from torch import nn
import torch.nn.functional as F

from models.sequential.FuXi import FuXi as _FuXi


class AdaptiveChannelGate(nn.Module):
    """Reweight position, time and semantic channels for each history token."""

    def __init__(self, dim, heads, width):
        super().__init__()
        self.heads = heads
        self.width = width
        # Zero initialization: gating starts as an identity map.
        self.weight = nn.Parameter(torch.zeros(3, dim))
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, h, x):
        b, n, _ = x.shape
        z = F.rms_norm(x, (x.shape[-1],), eps=1e-6)
        scale = 3.0 * F.softmax(F.linear(z, self.weight, self.bias), dim=-1)
        # Original FuXi concatenates channels within each attention head:
        # [B, N, heads, 3, width].
        h = h.reshape(b, n, self.heads, 3, self.width)
        h = h * scale[:, :, None, :, None]
        return h.reshape(b, n, -1)


class FuXiGate(_FuXi):
    """FuXi with optional adaptive channel gate (--channel_gate 1 enables)."""

    extra_log_args = list(_FuXi.extra_log_args) + ['channel_gate']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--channel_gate', type=int, choices=[0, 1], default=1,
                            help='Enable adaptive channel gating.')
        return _FuXi.parse_model_args(parser)

    def __init__(self, args, corpus):
        # Initialize all original FuXi weights before adding gates.
        super().__init__(args, corpus)
        self.channel_gate = int(args.channel_gate)
        if self.channel_gate:
            for block in self.blocks:
                block.gate = AdaptiveChannelGate(self.emb_size, block.h, block.dv)
