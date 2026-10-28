"""Validator model, dataset and positive-unlabeled loss for the pilot (#186; design #201).

The model scores one state: footprint + placed prefix (a list of blocks) + one candidate block. Higher means
"this can still become a building". It sees a list of blocks, not a 3D grid (#201, matching #198's storage
decision).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PREFIX = 512
SIZE_IDS = {4: 0, 8: 1, 16: 2, 32: 3}


class Examples(torch.utils.data.Dataset):
    """Examples from a build_dataset.py .npz. `labels` overrides the stored labels (shuffled-label control)."""

    def __init__(self, path, labels=None):
        z = np.load(path)
        self.fp, self.pcs, self.offs = z["fp"], z["pcs"], z["offs"]
        self.b, self.k, self.cand, self.pid = z["b"], z["k"], z["cand"], z["pid"]
        self.label = z["label"] if labels is None else labels
        self.group = z["group"]

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        b, k = int(self.b[i]), int(self.k[i])
        start = int(self.offs[b])
        prefix = self.pcs[max(start, start + k - MAX_PREFIX):start + k]
        return self.fp[b], prefix, self.cand[i], int(self.label[i])


def collate(batch):
    n = len(batch)
    longest = max(len(p) for _, p, _, _ in batch)
    blocks = np.zeros((n, longest + 1, 4), np.float32)     # prefix blocks, then the candidate last
    pad = np.ones((n, longest + 1), bool)
    for i, (_, p, c, _) in enumerate(batch):
        m = len(p)
        blocks[i, :m] = p
        blocks[i, m] = c                                    # candidate sits right after the real prefix
        pad[i, :m + 1] = False
    is_cand = np.zeros((n, longest + 1), bool)
    is_cand[np.arange(n), [len(p) for _, p, _, _ in batch]] = True
    fp = np.stack([f for f, _, _, _ in batch]).astype(np.float32)
    y = np.array([l for _, _, _, l in batch], np.float32)
    return (torch.from_numpy(fp), torch.from_numpy(blocks), torch.from_numpy(pad),
            torch.from_numpy(is_cand), torch.from_numpy(y))


class Validator(nn.Module):
    def __init__(self, d=128, layers=4, heads=4):
        super().__init__()
        self.fp_conv = nn.Sequential(                       # 64x64 footprint -> 8x8 tokens
            nn.Conv2d(1, 32, 4, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64, d, 4, 2, 1))
        self.fp_pos = nn.Parameter(torch.randn(64, d) * 0.02)
        self.block_in = nn.Linear(40, d)                    # centre/size + Fourier features of the centre
        self.size_emb = nn.Embedding(4, d)
        self.type_emb = nn.Embedding(3, d)                  # 0 footprint, 1 placed block, 2 candidate
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def block_tokens(self, blocks, is_cand):
        x, y, z, s = blocks.unbind(-1)
        c = torch.stack([(x + s / 2) / 64, (y + s / 2) / 64, (z + s / 2) / 64, s / 32], -1)
        freqs = (2.0 ** torch.arange(6, device=blocks.device)) * math.pi
        ang = c[..., :3, None] * freqs                       # [..., 3, 6]
        feats = torch.cat([c, ang.sin().flatten(-2), ang.cos().flatten(-2)], -1)   # 4 + 18 + 18 = 40
        size_id = torch.clamp(torch.log2(s.clamp(min=4)) - 2, 0, 3).long()
        t = self.type_emb(is_cand.long() + 1)
        return self.block_in(feats) + self.size_emb(size_id) + t

    def forward(self, fp, blocks, pad, is_cand):
        n = fp.shape[0]
        f = self.fp_conv(fp.unsqueeze(1)).flatten(2).transpose(1, 2) + self.fp_pos + self.type_emb.weight[0]
        tokens = torch.cat([self.cls.expand(n, -1, -1), f, self.block_tokens(blocks, is_cand)], 1)
        mask = torch.cat([torch.zeros(n, 1 + f.shape[1], dtype=torch.bool, device=pad.device), pad], 1)
        out = self.encoder(tokens, src_key_padding_mask=mask)
        return self.head(out[:, 0]).squeeze(-1)


def pu_loss(logits: torch.Tensor, label: torch.Tensor, theta: float) -> torch.Tensor:
    """Non-negative positive-unlabeled logistic loss (Kiryo et al. 2017), class-balanced.

    label == 1: real next piece (labelled positive). label == 0: swapped piece (unlabeled). `theta` is the
    assumed fraction of swaps that are in fact fine, distributed like the positives. theta == 0 is plain
    balanced BCE. The negative-class risk is estimated as (E_U[l(z, -)] - theta E_P[l(z, -)]) / (1 - theta)
    and clamped at zero so the estimate cannot go negative and over-fit the unlabeled set.
    """
    pos, unl = logits[label == 1], logits[label == 0]
    r_pos = F.softplus(-pos).mean()
    neg = (F.softplus(unl).mean() - theta * F.softplus(pos).mean()) / (1.0 - theta)
    return 0.5 * r_pos + 0.5 * torch.clamp(neg, min=0.0)
