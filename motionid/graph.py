"""Undirected SMPL-X skeleton graph and ST-GCN partitions."""

from __future__ import annotations

import numpy as np

from motionid.skeleton import BODY_JOINT_COUNT, PARENTS


def hop_distances(parents: tuple[int, ...] | np.ndarray, n_joints: int) -> np.ndarray:
    hops = np.zeros(n_joints, dtype=np.int32)
    for joint in range(1, n_joints):
        parent = int(parents[joint])
        hops[joint] = hops[parent] + 1
    return hops


def neighbor_pairs(parents: tuple[int, ...] | np.ndarray, n_joints: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for joint in range(1, n_joints):
        parent = int(parents[joint])
        if parent < 0:
            continue
        pairs.append((parent, joint))
        pairs.append((joint, parent))
    return pairs


def stgcn_adjacency(
    n_joints: int = BODY_JOINT_COUNT,
    parents: tuple[int, ...] | np.ndarray | None = None,
) -> np.ndarray:
    """(3, V, V) partitions: self, centripetal, centrifugal. Row-normalized."""
    parents = PARENTS if parents is None else parents
    hops = hop_distances(parents, n_joints)
    adj = np.zeros((3, n_joints, n_joints), dtype=np.float64)
    for i in range(n_joints):
        adj[0, i, i] = 1.0
    for i, j in neighbor_pairs(parents, n_joints):
        if hops[i] == hops[j]:
            adj[0, i, j] = 1.0
        elif hops[i] > hops[j]:
            adj[1, i, j] = 1.0  # toward root
        else:
            adj[2, i, j] = 1.0  # away from root
    for k in range(3):
        degree = adj[k].sum(axis=1, keepdims=True)
        adj[k] = adj[k] / np.clip(degree, 1e-6, None)
    return adj
