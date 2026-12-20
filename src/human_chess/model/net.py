"""Compact SE-ResNet (+ optional Transformer attention & attention policy head) for chess."""

from __future__ import annotations

import math

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

from human_chess.encoding import _POLICY_MOVES

_PROMO_TO_IDX = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, ratio: int = 4) -> None:
        super().__init__()
        hidden = max(channels // ratio, 4)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s), inplace=True)
        w, bias = self.fc2(s).chunk(2, dim=1)
        scale = torch.sigmoid(w).view(b, c, 1, 1)
        shift = bias.view(b, c, 1, 1)
        return x * scale + shift


class ResBlock(nn.Module):
    """Residual block with Squeeze-and-Excitation."""

    def __init__(self, channels: int, se_ratio: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, ratio=se_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.relu(x + out, inplace=True)


class BoardAttentionBlock(nn.Module):
    """Pre-LN Transformer block operating on 64 board square tokens."""

    def __init__(self, channels: int, num_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class AttentionPolicyHead(nn.Module):
    """Compact Lc0-style from-square / to-square attention policy head with underpromo bias."""

    def __init__(self, channels: int, d_k: int = 64) -> None:
        super().__init__()
        self.scale = 1.0 / math.sqrt(d_k)
        self.q_proj = nn.Linear(channels, d_k)
        self.k_proj = nn.Linear(channels, d_k)
        # Predicts per-destination-square underpromotion bias for (N, B, R)
        self.promo_proj = nn.Linear(channels, 3)

        from_idx = torch.tensor([m[0] for m in _POLICY_MOVES], dtype=torch.long)
        to_idx = torch.tensor([m[1] for m in _POLICY_MOVES], dtype=torch.long)
        promo_mask = torch.tensor([1.0 if m[2] is not None else 0.0 for m in _POLICY_MOVES], dtype=torch.float32)
        promo_idx = torch.tensor(
            [_PROMO_TO_IDX[m[2]] if m[2] is not None else 0 for m in _POLICY_MOVES],
            dtype=torch.long,
        )
        self.register_buffer("from_idx", from_idx, persistent=False)
        self.register_buffer("to_idx", to_idx, persistent=False)
        self.register_buffer("promo_mask", promo_mask, persistent=False)
        self.register_buffer("promo_idx", promo_idx, persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, 64, C)
        q = self.q_proj(tokens)
        k = self.k_proj(tokens)
        move_matrix = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B, 64, 64)
        logits = move_matrix[:, self.from_idx, self.to_idx]  # (B, 1858)

        promo_bias = self.promo_proj(tokens)  # (B, 64, 3)
        gathered_promo = promo_bias[:, self.to_idx, self.promo_idx] * self.promo_mask.to(promo_bias.dtype)
        return logits + gathered_promo


class HumanChessNet(nn.Module):
    """SE-ResNet (+ optional Transformer layers) outputting 1,858-move policy and 3-class WDL logits."""

    def __init__(
        self,
        num_blocks: int = 12,
        channels: int = 128,
        se_ratio: int = 4,
        policy_size: int = 1858,
        in_planes: int = 20,
        policy_head: str = "dense",
        num_attn_layers: int = 0,
        attn_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if policy_head not in ("dense", "attention"):
            raise ValueError(f"Unsupported policy_head: {policy_head!r}")

        self.policy_head_type = policy_head
        self.num_attn_layers = num_attn_layers
        self.config = {
            "num_blocks": num_blocks,
            "channels": channels,
            "se_ratio": se_ratio,
            "policy_size": policy_size,
            "in_planes": in_planes,
            "policy_head": policy_head,
            "num_attn_layers": num_attn_layers,
            "attn_heads": attn_heads,
            "dropout": dropout,
        }
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResBlock(channels, se_ratio=se_ratio) for _ in range(num_blocks)])

        if num_attn_layers > 0:
            self.pos_embed = nn.Parameter(torch.zeros(1, 64, channels))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.attn_blocks = nn.Sequential(
                *[BoardAttentionBlock(channels, num_heads=attn_heads, dropout=dropout) for _ in range(num_attn_layers)]
            )
            self.attn_norm = nn.LayerNorm(channels)
        else:
            self.pos_embed = None
            self.attn_blocks = None
            self.attn_norm = None

        # Policy head
        if policy_head == "dense":
            self.policy_conv = nn.Sequential(
                nn.Conv2d(channels, 32, kernel_size=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.policy_fc = nn.Linear(32 * 8 * 8, policy_size)
            self.policy_head = None
        else:
            self.policy_conv = None
            self.policy_fc = None
            self.policy_head = AttentionPolicyHead(channels, d_k=min(channels, 64))

        # WDL Value head
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(16 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.tower(self.stem(x))
        tokens = None
        if self.attn_blocks is not None and self.pos_embed is not None and self.attn_norm is not None:
            b, c, _, _ = feat.shape
            tokens = feat.flatten(2).transpose(1, 2) + self.pos_embed
            tokens = self.attn_norm(self.attn_blocks(tokens))
            feat = tokens.transpose(1, 2).view(b, c, 8, 8)

        if self.policy_head_type == "dense":
            p = self.policy_conv(feat).flatten(1)
            policy_logits = self.policy_fc(p)
        else:
            if tokens is None:
                tokens = feat.flatten(2).transpose(1, 2)
            policy_logits = self.policy_head(tokens)

        v = self.value_conv(feat).flatten(1)
        wdl_logits = self.value_fc(v)
        return policy_logits, wdl_logits
