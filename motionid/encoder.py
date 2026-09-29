"""Small ST-GCN identity encoder: (N, T, V, 3) → L2-normalized embedding."""

from __future__ import annotations

import torch
from torch import nn

from motionid.graph import stgcn_adjacency
from motionid.skeleton import BODY_JOINT_COUNT


class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, adjacency: torch.Tensor, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        n_subset = adjacency.shape[0]
        self.register_buffer("adjacency", adjacency)
        self.gcn = nn.Conv2d(in_channels, out_channels * n_subset, kernel_size=1)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(9, 1),
                stride=(stride, 1),
                padding=(4, 0),
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        if in_channels == out_channels and stride == 1:
            self.residual: nn.Module = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)
        self.n_subset = n_subset
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, _c, t, v = x.shape
        y = self.gcn(x)
        y = y.view(n, self.n_subset, self.out_channels, t, v)
        y = torch.einsum("nkctv,kvw->nctw", y, self.adjacency)
        y = self.tcn(y)
        return self.relu(y + self.residual(x))


class IdentityEncoder(nn.Module):
    def __init__(
        self,
        n_joints: int = BODY_JOINT_COUNT,
        embed_dim: int = 128,
        channels: tuple[int, ...] = (64, 64, 128),
        dropout: float = 0.1,
    ):
        super().__init__()
        adj = torch.as_tensor(stgcn_adjacency(n_joints), dtype=torch.float32)
        blocks: list[nn.Module] = []
        in_c = 3
        for i, out_c in enumerate(channels):
            stride = 2 if i == len(channels) - 1 else 1
            blocks.append(STGCNBlock(in_c, out_c, adj, stride=stride, dropout=dropout))
            in_c = out_c
        self.blocks = nn.Sequential(*blocks)
        self.pool_norm = nn.BatchNorm1d(in_c)
        self.fc = nn.Linear(in_c, embed_dim)
        self.embed_dim = embed_dim
        self.n_joints = n_joints

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        """joints: (N, T, V, 3) → (N, D) unit vectors."""
        if joints.ndim != 4 or joints.shape[-1] != 3:
            raise ValueError(f"expected (N, T, V, 3), got {tuple(joints.shape)}")
        x = joints.permute(0, 3, 1, 2).contiguous()
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
        x = self.pool_norm(x)
        x = self.fc(x)
        return torch.nn.functional.normalize(x, dim=-1)


def infonce_paired(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Symmetric NT-Xent. z_* are (B, D) L2-normalized; row i is the positive for row i."""
    logits = z_a @ z_b.T / temperature
    target = torch.arange(z_a.shape[0], device=z_a.device)
    loss_ab = torch.nn.functional.cross_entropy(logits, target)
    loss_ba = torch.nn.functional.cross_entropy(logits.T, target)
    return 0.5 * (loss_ab + loss_ba)
