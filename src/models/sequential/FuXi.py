# -*- coding: UTF-8 -*-

""" FuXi-alpha
Reference:
    "FuXi-alpha: Scaling Recommendation Model with Feature Interaction Enhanced Transformer"
    Ye & Guo, WWW Companion 2025. arXiv:2502.03036
Note:
    Re-implemented inside the ReChorus dense-tensor framework. The official code is built
    on Meta generative-recommenders (fbgemm jagged tensors); this version drops the jagged
    conversion and operates on [B, N, D] padded tensors, keeping the AMS three-channel
    attention, the u-gating and the multistage FFN (MFFN) faithful to the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (no mean centering), used by FuXi."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SeparatedRelativeBias(nn.Module):
    """Separated relative position bias and log-bucketed relative time bias.

    Implements the two bias tables used by the temporal / positional channels of AMS:
      - position table: length 2N-1, indexed by relative distance j - i;
      - time table:     num_buckets + 1, indexed by log-bucketed |t_i - t_j|.
    """

    def __init__(self, max_len, num_buckets=128, eps=1e-6):
        super().__init__()
        self.max_len = max_len
        self.num_buckets = num_buckets
        self.pos_w = nn.Parameter(torch.empty(2 * max_len - 1).normal_(mean=0, std=0.02))
        self.ts_w = nn.Parameter(torch.empty(num_buckets + 1).normal_(mean=0, std=0.02))

        i = torch.arange(max_len)
        rel = i[:, None] - i[None, :]          # i - j, >= 0 under the causal mask
        idx = (max_len - 1) - rel              # index in [0, 2N-2]
        self.register_buffer("pos_idx", idx)

    @staticmethod
    def bucketize(t):
        return (torch.log(t.abs().clamp(min=1)) / 0.301).long()

    def forward(self, times, valid):
        """
        Args:
            times: [B, N] interaction timestamps (0 for padding).
            valid: [B, N] 1 for a real item, 0 for padding.
        Returns:
            pos_bias [B, N, N], ts_bias [B, N, N]
        """
        B, N = times.shape
        times_f = times.float()

        pos_bias = self.pos_w[self.pos_idx[:N, :N]][None].expand(B, N, N)

        dt = times_f[:, :, None] - times_f[:, None, :]     # t_i - t_j, symmetric in abs
        bucket = self.bucketize(dt).clamp(0, self.num_buckets)
        ts_bias = self.ts_w[bucket]
        return pos_bias, ts_bias


class MFFN(nn.Module):
    """Multistage Feed-Forward Network.

    Stage 1:  o = dropout(ams_out) W0 + x0          (residual from block input)
    Stage 2:  h = SiLU(o' W1) * (o' W3); o = h W2 + o
              where o' = dropout(RMSNorm(o)).
    When single_stage is True, stage 2 is skipped (ablation: plain single-stage MLP).
    """

    def __init__(self, ams_out_size, input_size, hidden_size, output_size, dropout,
                 single_stage=False, bias=False, eps=1e-6):
        super().__init__()
        self.lin0 = nn.Linear(ams_out_size, input_size)
        self.is_single_stage = single_stage
        self.dropout = dropout
        self.norm = RMSNorm(input_size, eps)
        if not single_stage:
            self.lin1 = nn.Linear(input_size, hidden_size, bias=bias)
            self.lin2 = nn.Linear(hidden_size, output_size, bias=bias)
            self.lin3 = nn.Linear(input_size, hidden_size, bias=bias)

    def forward(self, X, X0):
        X = self.lin0(F.dropout(X, p=self.dropout, training=self.training)) + X0
        if not self.is_single_stage:
            n = self.norm(X)
            n = F.dropout(n, p=self.dropout, training=self.training)
            hidden = F.silu(self.lin1(n)) * self.lin3(n)
            X = self.lin2(hidden) + X
        return X


class FuXiBlock(nn.Module):
    """One FuXi block: RMSNorm -> AMS three-channel attention + u-gating -> MFFN."""

    def __init__(self, embedding_dim, dv, dqk, num_heads, dropout, num_buckets,
                 ffn_multiply, ffn_single_stage, max_len, eps=1e-6):
        super().__init__()
        self.D = embedding_dim
        self.dv = dv
        self.dqk = dqk
        self.h = num_heads
        self.dropout = dropout

        self.input_norm = RMSNorm(embedding_dim, eps)
        self.rel_bias = SeparatedRelativeBias(max_len, num_buckets, eps)

        # Single uvqk projection matrix, split into u, v, q, k (official "uvqk" config).
        self.u_dim = dv * num_heads * 3
        self.v_dim = dv * num_heads
        self.qk_dim = dqk * num_heads
        self.uvqk = nn.Linear(embedding_dim, self.u_dim + self.v_dim + 2 * self.qk_dim,
                               bias=False)

        self.ams_norm = RMSNorm(dv * num_heads * 3, eps)
        hidden = int(embedding_dim * ffn_multiply)
        self.mffn = MFFN(
            ams_out_size=dv * num_heads * 3,
            input_size=embedding_dim,
            hidden_size=hidden,
            output_size=embedding_dim,
            dropout=dropout,
            single_stage=ffn_single_stage,
            eps=eps,
        )
        # Optional adaptive channel gate, mounted by FuXiGate; None for baseline.
        self.gate = None

    def forward(self, x, times, valid):
        B, N, D = x.shape
        x0 = x
        normed = self.input_norm(x)

        proj = F.silu(self.uvqk(normed))
        u, v, q, k = torch.split(
            proj, [self.u_dim, self.v_dim, self.qk_dim, self.qk_dim], dim=-1)

        q = q.view(B, N, self.h, self.dqk)
        k = k.view(B, N, self.h, self.dqk)
        v = v.view(B, N, self.h, self.dv)

        # Causal mask; padding keys cannot be attended to.
        causal = torch.tril(torch.ones(N, N, device=x.device, dtype=torch.bool))
        mask_h = causal[None, None, :, :] & valid[:, None, None, :].bool()   # [B,1,N,N]
        mask_b = causal[None, :, :] & valid[:, None, :].bool()               # [B,1,N,N]

        # Semantic (q-k) channel: a = silu(q k^T) / N.
        qk = torch.einsum("bnhd,bmhd->bhnm", q, k)
        qk = F.silu(qk) / N
        qk = qk.masked_fill(~mask_h, 0.0)

        # Temporal / positional channels.
        pos_bias, ts_bias = self.rel_bias(times, valid)
        pos_bias = pos_bias.masked_fill(~mask_b, 0.0)
        ts_bias = ts_bias.masked_fill(~mask_b, 0.0)

        # Three channels share the same value matrix v.
        out_latent = torch.einsum("bhnm,bmhd->bnhd", qk, v)
        out_pos = torch.einsum("bnm,bmhd->bnhd", pos_bias, v)
        out_ts = torch.einsum("bnm,bmhd->bnhd", ts_bias, v)
        attn_out = torch.cat([out_pos, out_ts, out_latent], dim=-1)   # [B, N, h, 3*dv]
        attn_out = attn_out.reshape(B, N, self.h * self.dv * 3)       # [B, N, h*dv*3]

        # u-gating: element-wise multiply with RMSNorm of the concatenated output.
        ams_out = u * self.ams_norm(attn_out)
        if self.gate is not None:
            ams_out = self.gate(ams_out, x0)
        out = self.mffn(ams_out, x0)
        return out


class FuXi(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'dv', 'dqk', 'ffn_multiply']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=50,
                            help='Item embedding dimension.')
        parser.add_argument('--num_layers', type=int, default=2,
                            help='Number of stacked FuXi blocks.')
        parser.add_argument('--num_heads', type=int, default=1,
                            help='Number of attention heads.')
        parser.add_argument('--dv', type=int, default=50,
                            help='Value head dimension.')
        parser.add_argument('--dqk', type=int, default=50,
                            help='Query/Key head dimension.')
        parser.add_argument('--ffn_multiply', type=float, default=1,
                            help='Hidden-size multiplier of the MFFN.')
        parser.add_argument('--num_buckets', type=int, default=128,
                            help='Number of relative-time buckets.')
        parser.add_argument('--ffn_single_stage', type=int, default=0,
                            help='Ablation: use single-stage FFN (0/1).')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.max_his = args.history_max
        self.num_layers = args.num_layers
        self.num_heads = args.num_heads
        self.dv = args.dv
        self.dqk = args.dqk
        self.num_buckets = args.num_buckets
        self.single_stage = bool(args.ffn_single_stage)

        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)

        self.blocks = nn.ModuleList([
            FuXiBlock(embedding_dim=self.emb_size, dv=self.dv, dqk=self.dqk,
                      num_heads=self.num_heads, dropout=self.dropout,
                      num_buckets=self.num_buckets, ffn_multiply=args.ffn_multiply,
                      ffn_single_stage=self.single_stage, max_len=self.max_his)
            for _ in range(self.num_layers)
        ])
        self.apply(self.init_weights)

    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']                 # [B, C]
        history = feed_dict['history_items']         # [B, N]
        times = feed_dict['history_times']           # [B, N]
        lengths = feed_dict['lengths']               # [B]
        B, N = history.shape

        valid = (history > 0).long()
        x = self.i_embeddings(history)

        # Learnable absolute position embedding (most-recent first, following SASRec).
        len_range = torch.arange(self.max_his, device=self.device)
        position = (lengths[:, None] - len_range[None, :N]) * valid
        x = x + self.p_embeddings(position)

        for block in self.blocks:
            x = block(x, times, valid)
        x = x * valid[:, :, None].float()

        # Current-state embedding at the last valid position.
        his_vec = x[torch.arange(B), lengths - 1, :]
        i_vec = self.i_embeddings(i_ids)
        prediction = (his_vec[:, None, :] * i_vec).sum(-1)
        return {'prediction': prediction.view(B, -1)}
