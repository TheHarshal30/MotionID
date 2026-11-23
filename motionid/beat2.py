"""BEAT2 English v2.0.0: inventory, identity-disjoint splits, clip processing."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from motionid.canonicalize import CanonicalizeConfig, canonicalize
from motionid.io import save_windows
from motionid.pipeline import PipelineConfig
from motionid.smplx_fk import DEFAULT_SMPLX_NEUTRAL, SmplxNeutral, load_smplx_neutral
from motionid.pairs import pairs_from_manifest_split, save_pairs
from motionid.probe import ProbeResult, run_bone_length_probe, run_feature_probe
from motionid.windows import motion_energy, window_sequence

DEFAULT_BEAT2_ROOT = Path(os.environ.get("MOTIONID_BEAT2_ROOT", "/mnt/disk1/sai/BEAT2/beat_english_v2.0.0"))
DEFAULT_PROCESSED = Path(os.environ.get("MOTIONID_PROCESSED", "/mnt/disk1/vaishnavi/motionid/processed"))
MOTION_SUBDIR = "smplxflame_30"
STEM_RE = re.compile(r"^(?P<sid>\d+)_(?P<name>[A-Za-z]+)_")


@dataclass(frozen=True)
class ClipRef:
    path: str
    stem: str
    speaker_id: int
    speaker_name: str

    @property
    def path_obj(self) -> Path:
        return Path(self.path)


def parse_beat2_stem(stem: str) -> tuple[int, str]:
    match = STEM_RE.match(stem)
    if not match:
        raise ValueError(f"cannot parse BEAT2 stem {stem!r}")
    return int(match.group("sid")), match.group("name")


def list_clips(beat2_root: str | Path | None = None) -> list[ClipRef]:
    root = Path(beat2_root) if beat2_root is not None else DEFAULT_BEAT2_ROOT
    motion_dir = root / MOTION_SUBDIR
    if not motion_dir.is_dir():
        raise FileNotFoundError(f"BEAT2 motion dir missing: {motion_dir}")
    clips: list[ClipRef] = []
    for path in sorted(motion_dir.glob("*.npz")):
        speaker_id, name = parse_beat2_stem(path.stem)
        clips.append(
            ClipRef(
                path=str(path),
                stem=path.stem,
                speaker_id=speaker_id,
                speaker_name=name,
            )
        )
    if not clips:
        raise FileNotFoundError(f"no .npz clips in {motion_dir}")
    return clips


def speaker_disjoint_split(
    speaker_ids: list[int] | np.ndarray,
    *,
    n_val: int = 4,
    n_test: int = 4,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Partition unique speaker ids. Official train_test_split.csv is clip-based — do not use it."""
    unique = np.unique(np.asarray(speaker_ids, dtype=np.int32))
    if n_val + n_test >= len(unique):
        raise ValueError(
            f"need more speakers than n_val+n_test ({n_val}+{n_test}), got {len(unique)}"
        )
    rng = np.random.default_rng(seed)
    order = unique.copy()
    rng.shuffle(order)
    test = [int(x) for x in order[:n_test]]
    val = [int(x) for x in order[n_test : n_test + n_val]]
    train = [int(x) for x in order[n_test + n_val :]]
    train, val, test = sorted(train), sorted(val), sorted(test)
    overlap = set(train) & set(val) | set(train) & set(test) | set(val) & set(test)
    if overlap:
        raise RuntimeError(f"split leaked speakers {overlap}")
    return {"train": train, "val": val, "test": test}


def assign_split(speaker_id: int, splits: dict[str, list[int]]) -> str:
    for name, ids in splits.items():
        if int(speaker_id) in ids:
            return name
    raise KeyError(f"speaker {speaker_id} not in splits")


def load_beat2_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        poses = np.asarray(data["poses"], dtype=np.float64)
        trans = np.asarray(data["trans"], dtype=np.float64)
        betas = np.asarray(data["betas"], dtype=np.float64)
        fps = float(np.asarray(data["mocap_frame_rate"])) if "mocap_frame_rate" in data.files else 30.0
    if poses.ndim != 2 or poses.shape[1] != 165:
        raise ValueError(f"{path}: expected poses (T, 165), got {poses.shape}")
    if trans.shape[0] != poses.shape[0]:
        raise ValueError(f"{path}: trans {trans.shape} vs poses {poses.shape}")
    return {"poses": poses, "trans": trans, "betas": betas, "fps": fps}


def fk_clip(
    path: str | Path,
    model: SmplxNeutral,
    *,
    n_joints: int = 22,
    zero_betas: bool = True,
    hands_only: bool = False,
) -> tuple[np.ndarray, float]:
    """Default (zero_betas=True) = mean SMPL-X body, so rest-pose bone *directions* carry no body shape.

    zero_betas=False (person betas) is only for the morphology probe's "before" condition and ablations.
    """
    packed = load_beat2_npz(path)
    betas = np.zeros_like(packed["betas"]) if zero_betas else packed["betas"]
    poses, trans = packed["poses"], packed["trans"]
    if hands_only:
        # Fingers articulate on a fixed T-pose body: root, body, jaw and eye rotations (joints 0-24) and
        # translation are zeroed, so finger joints move in a fixed wrist frame (no arm / posture info).
        if n_joints != 55:
            raise ValueError("hands_only needs n_joints=55")
        poses = np.array(poses, copy=True)
        poses[:, : 25 * 3] = 0.0
        trans = np.zeros_like(trans)
    # Hand poses are used as stored (no SMPL-X hands_mean added, i.e. smplx flat_hand_mean=True): BEAT2's
    # mean hand pose correlates 0.92 with hands_mean, so the stored values are absolute, not offsets.
    joints = model.joints(poses, trans, betas, n_joints=n_joints)
    return joints, packed["fps"]


def windows_from_joints(
    joints: np.ndarray,
    *,
    canonicalize_joints: bool,
    pipeline: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (N, W, J, 3) windows and frame starts. Energy gate uses the posed sequence."""
    posed = canonicalize(joints, pipeline.canonicalize) if canonicalize_joints else np.asarray(
        joints, dtype=np.float64
    )
    cfg = pipeline.windows
    t_count = posed.shape[0]
    w = cfg.window_frames
    if t_count < w:
        empty = np.zeros((0, w) + posed.shape[1:], dtype=np.float64)
        return empty, np.zeros((0,), dtype=np.int32)
    starts: list[int] = []
    kept: list[np.ndarray] = []
    for start in range(0, t_count - w + 1, cfg.stride):
        clip = posed[start : start + w]
        if motion_energy(clip) >= cfg.min_energy:
            kept.append(clip)
            starts.append(start)
    if not kept:
        empty = np.zeros((0, w) + posed.shape[1:], dtype=np.float64)
        return empty, np.zeros((0,), dtype=np.int32)
    return np.stack(kept, axis=0), np.asarray(starts, dtype=np.int32)


def aligned_raw_and_canonical_windows(
    joints: np.ndarray,
    pipeline: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Same frame ranges for raw (morphology present) and canonical windows."""
    canonical, starts = windows_from_joints(joints, canonicalize_joints=True, pipeline=pipeline)
    if starts.size == 0:
        w = pipeline.windows.window_frames
        empty = np.zeros((0, w) + joints.shape[1:], dtype=np.float64)
        return empty, empty
    w = pipeline.windows.window_frames
    raw = np.stack([joints[s : s + w] for s in starts], axis=0)
    return raw, canonical


def process_clip_to_canonical_windows(
    path: str | Path,
    model: SmplxNeutral,
    pipeline: PipelineConfig,
    *,
    zero_betas: bool = True,
    hands_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    joints, fps = fk_clip(path, model, n_joints=pipeline.canonicalize.n_joints, zero_betas=zero_betas, hands_only=hands_only)
    windows = window_sequence(canonicalize(joints, pipeline.canonicalize), pipeline.windows)
    return windows, joints, fps


def write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def prepare_beat2(
    *,
    beat2_root: str | Path = DEFAULT_BEAT2_ROOT,
    out_dir: str | Path = DEFAULT_PROCESSED,
    smplx_path: str | Path = DEFAULT_SMPLX_NEUTRAL,
    n_joints: int = 22,
    n_val: int = 4,
    n_test: int = 4,
    seed: int = 0,
    max_clips: int | None = None,
    pipeline: PipelineConfig | None = None,
    zero_betas: bool = True,
    hands_only: bool = False,
    min_energy: float | None = None,
) -> dict:
    from motionid.windows import WindowConfig

    pipeline = pipeline or PipelineConfig(canonicalize=CanonicalizeConfig(n_joints=n_joints))
    if min_energy is not None:
        w = pipeline.windows
        pipeline = PipelineConfig(canonicalize=pipeline.canonicalize,
                                  windows=WindowConfig(window_frames=w.window_frames, stride=w.stride, min_energy=min_energy, fps=w.fps))
    if pipeline.canonicalize.n_joints != n_joints:
        pipeline = PipelineConfig(
            canonicalize=CanonicalizeConfig(n_joints=n_joints),
            windows=pipeline.windows,
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_smplx_neutral(smplx_path)
    clips = list_clips(beat2_root)
    if max_clips is not None:
        clips = clips[: int(max_clips)]
    speakers = [c.speaker_id for c in clips]
    splits = speaker_disjoint_split(speakers, n_val=n_val, n_test=n_test, seed=seed)

    records: list[dict] = []
    content_id = 0
    for i, clip in enumerate(clips):
        split = assign_split(clip.speaker_id, splits)
        windows, joints, fps = process_clip_to_canonical_windows(clip.path, model, pipeline, zero_betas=zero_betas, hands_only=hands_only)
        rel = Path("windows") / split / f"{clip.stem}.npz"
        dest = out_dir / rel
        save_windows(
            dest,
            windows,
            np.full((windows.shape[0],), clip.speaker_id, dtype=np.int32),
            np.full((windows.shape[0],), content_id, dtype=np.int32),
            fps=fps,
            extra={"stem": np.array(clip.stem)},
        )
        records.append(
            {
                **asdict(clip),
                "split": split,
                "content_id": content_id,
                "n_frames": int(joints.shape[0]),
                "n_windows": int(windows.shape[0]),
                "relpath": str(rel),
                "fps": fps,
            }
        )
        content_id += 1
        if (i + 1) % 50 == 0 or i + 1 == len(clips):
            print(f"prepared {i + 1}/{len(clips)} clips")

    manifest = {
        "beat2_root": str(Path(beat2_root)),
        "smplx": str(Path(smplx_path)),
        "fk_betas": "zero" if zero_betas else "file",
        "input": "hands_only" if hands_only else "full",
        "flat_hand_mean": True,
        "n_joints": n_joints,
        "window_frames": pipeline.windows.window_frames,
        "stride": pipeline.windows.stride,
        "min_energy": pipeline.windows.min_energy,
        "splits": splits,
        "clips": records,
    }
    write_manifest(out_dir / "manifest.json", manifest)
    write_manifest(out_dir / "splits.json", splits)
    pair_dir = out_dir / "pairs"
    for split_name in ("train", "val", "test"):
        packed = pairs_from_manifest_split(records, split_name, seed=seed)
        save_pairs(pair_dir / f"{split_name}.npz", packed)
        n_pos = int((packed["label"] == 1).sum())
        n_neg = int((packed["label"] == 0).sum())
        print(f"pairs {split_name}: pos={n_pos} neg={n_neg}")
    return manifest


def _subsample_clips_per_speaker(
    clips: list[ClipRef],
    *,
    clips_per_speaker: int,
    seed: int,
) -> list[ClipRef]:
    rng = np.random.default_rng(seed)
    by_spk: dict[int, list[ClipRef]] = {}
    for clip in clips:
        by_spk.setdefault(clip.speaker_id, []).append(clip)
    picked: list[ClipRef] = []
    for spk in sorted(by_spk):
        group = by_spk[spk]
        if len(group) <= clips_per_speaker:
            picked.extend(group)
        else:
            idx = rng.choice(len(group), size=clips_per_speaker, replace=False)
            picked.extend(group[int(i)] for i in idx)
    return picked


HAND_JOINTS_LEFT = tuple(range(25, 40))
HAND_JOINTS_RIGHT = tuple(range(40, 55))


def _rest_shape_features(model: SmplxNeutral, betas: np.ndarray, pipeline: PipelineConfig, *, bones: str = "all") -> np.ndarray:
    """Canonicalized rest pose (zero rotations) flattened: identity-free iff the body model is shared.

    bones="hands": finger joints relative to their wrist only (left 25-39 vs 20, right 40-54 vs 21).
    """
    n = pipeline.canonicalize.n_joints
    rest = canonicalize(model.joints(np.zeros((1, 165)), np.zeros((1, 3)), betas, n_joints=n), pipeline.canonicalize)[0]
    if bones == "hands":
        return np.concatenate([(rest[list(HAND_JOINTS_LEFT)] - rest[20]).reshape(-1),
                               (rest[list(HAND_JOINTS_RIGHT)] - rest[21]).reshape(-1)])
    return rest.reshape(-1)


def _bone_probe(windows: np.ndarray, y: np.ndarray, n_joints: int, bones: str, seed: int) -> ProbeResult:
    if bones == "all":
        return run_bone_length_probe(windows, y, n_joints=n_joints, seed=seed)
    from motionid.canonicalize import mean_bone_lengths
    from motionid.skeleton import Skeleton

    feats = mean_bone_lengths(np.asarray(windows, dtype=np.float64), Skeleton.smplx(n_joints))  # (N, J-1), bone j at j-1
    return run_feature_probe(feats[:, 24:], y, seed=seed)  # bones whose child is a finger joint (25..54)


def morphology_probe_beat2(
    *,
    beat2_root: str | Path = DEFAULT_BEAT2_ROOT,
    smplx_path: str | Path = DEFAULT_SMPLX_NEUTRAL,
    n_joints: int = 22,
    clips_per_speaker: int = 6,
    max_windows_per_clip: int = 8,
    seed: int = 0,
    pipeline: PipelineConfig | None = None,
    zero_betas: bool = True,
    bones: str = "all",
) -> dict[str, ProbeResult]:
    """Identity probes on real BEAT2.

    before         -- bone lengths, person-betas FK, raw joints. Must be HIGH (morphology present).
    after_retarget -- bone lengths, person-betas FK + canonicalize. Must be ~chance (retarget works).
    pipeline       -- bone lengths of what prepare-beat2 writes (mean body unless zero_betas=False). ~chance.
    rest_shape     -- joint positions of the canonicalized REST pose under the pipeline's body model.
                      ~chance with the mean body; HIGH with person betas, because retargeting keeps
                      shape-dependent bone directions (the leak bone lengths cannot see).
    """
    pipeline = pipeline or PipelineConfig(canonicalize=CanonicalizeConfig(n_joints=n_joints))
    model = load_smplx_neutral(smplx_path)
    clips = _subsample_clips_per_speaker(
        list_clips(beat2_root), clips_per_speaker=clips_per_speaker, seed=seed
    )
    raw_list: list[np.ndarray] = []
    canon_list: list[np.ndarray] = []
    pipe_list: list[np.ndarray] = []
    pipe_spk: list[int] = []
    speakers: list[int] = []
    rest_feats: list[np.ndarray] = []
    rest_spk: list[int] = []
    rng = np.random.default_rng(seed)
    for i, clip in enumerate(clips):
        packed = load_beat2_npz(clip.path)
        joints = model.joints(packed["poses"], packed["trans"], packed["betas"], n_joints=n_joints)
        betas_used = np.zeros_like(packed["betas"]) if zero_betas else packed["betas"]
        rest_feats.append(_rest_shape_features(model, betas_used, pipeline, bones=bones))
        rest_spk.append(clip.speaker_id)
        raw_w, canon_w = aligned_raw_and_canonical_windows(joints, pipeline)
        if raw_w.shape[0] == 0:
            continue
        pick = None
        if raw_w.shape[0] > max_windows_per_clip:
            pick = rng.choice(raw_w.shape[0], size=max_windows_per_clip, replace=False)
            raw_w = raw_w[pick]
            canon_w = canon_w[pick]
        if zero_betas:
            j0 = model.joints(packed["poses"], packed["trans"], np.zeros_like(packed["betas"]), n_joints=n_joints)
            _, pipe_w = aligned_raw_and_canonical_windows(j0, pipeline)
            if pipe_w.shape[0] == 0:
                continue
            pipe_w = pipe_w[rng.choice(pipe_w.shape[0], size=min(raw_w.shape[0], pipe_w.shape[0]), replace=False)]
        else:
            pipe_w = canon_w
        raw_list.append(raw_w)
        canon_list.append(canon_w)
        pipe_list.append(pipe_w)
        pipe_spk.extend([clip.speaker_id] * pipe_w.shape[0])
        speakers.extend([clip.speaker_id] * raw_w.shape[0])
        if (i + 1) % 20 == 0 or i + 1 == len(clips):
            print(f"probe fk {i + 1}/{len(clips)}")
    if not raw_list:
        raise RuntimeError("no windows survived the energy gate")
    y = np.asarray(speakers, dtype=np.int32)
    pipe = np.concatenate(pipe_list, axis=0)
    y_pipe = np.asarray(pipe_spk, dtype=np.int32)
    return {
        "before": _bone_probe(np.concatenate(raw_list), y, n_joints, bones, seed),
        "after_retarget": _bone_probe(np.concatenate(canon_list), y, n_joints, bones, seed),
        "pipeline": _bone_probe(pipe, y_pipe, n_joints, bones, seed),
        "rest_shape": run_feature_probe(np.stack(rest_feats), np.asarray(rest_spk), seed=seed),
    }

