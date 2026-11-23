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


# --------------------------------------------------------------------------- round 2 architectures

class StatsMLP(nn.Module):
    """Posture branch: per-joint mean and std over the window -> MLP. No temporal order is seen."""

    def __init__(self, n_joints: int, out_dim: int = 128, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        d = 2 * n_joints * 3
        self.norm = nn.BatchNorm1d(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, out_dim),
        )

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        n = joints.shape[0]
        feats = torch.cat([joints.mean(dim=1).reshape(n, -1), joints.std(dim=1).reshape(n, -1)], dim=1)
        return self.mlp(self.norm(feats))


class StatsEncoder(nn.Module):
    """arch='stats': posture-only learned encoder (InfoNCE), L2-normalized output."""

    def __init__(self, n_joints: int = BODY_JOINT_COUNT, embed_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.posture = StatsMLP(n_joints, embed_dim, dropout=dropout)
        self.embed_dim, self.n_joints = embed_dim, n_joints

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.posture(joints), dim=-1)


class PostureDynamicsEncoder(nn.Module):
    """arch='pdnet': explicit posture branch (window mean/std MLP) + movement residual branch
    (ST-GCN on the window with its mean pose subtracted), concatenated and linearly fused."""

    def __init__(self, n_joints: int = BODY_JOINT_COUNT, embed_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.posture = StatsMLP(n_joints, 128, dropout=dropout)
        self.dynamics = IdentityEncoder(n_joints=n_joints, embed_dim=128, dropout=dropout)
        self.fuse = nn.Linear(256, embed_dim)
        self.embed_dim, self.n_joints = embed_dim, n_joints

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        p = torch.nn.functional.normalize(self.posture(joints), dim=-1)
        d = self.dynamics(joints - joints.mean(dim=1, keepdim=True))
        return torch.nn.functional.normalize(self.fuse(torch.cat([p, d], dim=-1)), dim=-1)


ARCHS = ("stgcn", "stats", "pdnet")


def build_encoder(arch: str = "stgcn", *, n_joints: int = BODY_JOINT_COUNT, embed_dim: int = 128, dropout: float = 0.1) -> nn.Module:
    if arch == "stgcn":
        return IdentityEncoder(n_joints=n_joints, embed_dim=embed_dim, dropout=dropout)
    if arch == "stats":
        return StatsEncoder(n_joints=n_joints, embed_dim=embed_dim, dropout=dropout)
    if arch == "pdnet":
        return PostureDynamicsEncoder(n_joints=n_joints, embed_dim=embed_dim, dropout=dropout)
    raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")


def load_encoder_from_payload(payload: dict) -> nn.Module:
    """Rebuild any checkpointed encoder (old checkpoints have no 'arch' key -> ST-GCN)."""
    model = build_encoder(str(payload.get("arch", "stgcn")), n_joints=int(payload["n_joints"]), embed_dim=int(payload["embed_dim"]))
    model.load_state_dict(payload["model"])
    return model
