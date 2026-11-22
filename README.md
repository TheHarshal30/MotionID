# MotionID Stage 1

Pose canonicalization and a morphology-leak probe. Identity training (InfoNCE) is next; this repo currently proves that body shape can be stripped before any encoder is trained.

## Setup

```bash
cd MotionID
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Morphology sanity check (no BEAT2 required)

Eight synthetic identities with different height / arm / leg proportions perform the same family of motions. A linear classifier on bone lengths should identify people **before** canonicalization and fail **after**.

```bash
python -m motionid.cli synth-probe --out data/synthetic/windows.npz
pytest
```

## Pose files

Canonicalize a single clip stored as `(T, J, 3)` `.npy` or `.npz` with a `joints` key (22 body joints, or 55 for full SMPL-X):

```bash
python -m motionid.cli canonicalize path/to/clip.npy path/to/clip_canon.npy
```

BEAT2 loaders land in the next milestone (identity-disjoint splits + pair mining). Drop SMPL-X joint-position sequences under `data/raw/` when you have them.
