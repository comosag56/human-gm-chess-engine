"""Compact Squeeze-and-Excitation ResNet for chess policy + WDL value prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """Pre-activation-style residual block with Squeeze-and-Excitation."""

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


class HumanChessNet(nn.Module):
    """Compact SE-ResNet outputting 1,858-move policy logits and 3-class WDL logits."""

    def __init__(
        self,
        num_blocks: int = 12,
        channels: int = 128,
        se_ratio: int = 4,
        policy_size: int = 1858,
        in_planes: int = 20,
    ) -> None:
        super().__init__()
        self.config = {
            "num_blocks": num_blocks,
            "channels": channels,
            "se_ratio": se_ratio,
            "policy_size": policy_size,
            "in_planes": in_planes,
        }
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResBlock(channels, se_ratio=se_ratio) for _ in range(num_blocks)])

        # Policy head
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(32 * 8 * 8, policy_size)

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
        p = self.policy_conv(feat).flatten(1)
        policy_logits = self.policy_fc(p)
        v = self.value_conv(feat).flatten(1)
        wdl_logits = self.value_fc(v)
        return policy_logits, wdl_logits
