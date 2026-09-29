# MotionID Stage 1

Recognize a person from how they move. Pose canonicalization strips body shape, an ST-GCN (E1) is trained for open-set identity verification on BEAT2, and E2–E4 compare it to frozen baselines, test enrolment vs N, and test real vs generated motion. Results are in PROGRESS.md; the plan is in TODO.md.

## Paths

Defaults point at the GPU server. Override with environment variables:

| Variable | Meaning |
|---|---|
| `MOTIONID_BEAT2_ROOT` | BEAT2 English v2.0.0 directory |
| `MOTIONID_PROCESSED` | canonical windows, splits, pairs |
| `MOTIONID_RUNS` | training / eval outputs |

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

## BEAT2 (this machine)

Read English v2.0.0 in place. Convert SMPL-X `poses`+`trans` with the 2020 neutral model already on disk, canonicalize, window, and write speaker-disjoint lists under `/mnt/disk1/vaishnavi/motionid/processed/`.

```bash
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate /home/vaishnavi/envs/motionid
cd /home/vaishnavi/MotionID

python -m motionid.cli beat2-probe --json /mnt/disk1/vaishnavi/motionid/processed/probe_beat2.json
python -m motionid.cli prepare-beat2
```

Do not use `train_test_split.csv` as the identity split. Do not copy BEAT2 onto `/`.

## E1 identity encoder

Small ST-GCN, 128-D L2 embedding, InfoNCE on same-speaker / different-clip windows. Metrics are open-set EER/AUC with speaker-level bootstrap (not closed-set accuracy).

```bash
export CUDA_VISIBLE_DEVICES=0
python -m motionid.cli train-e1 --out /mnt/disk1/vaishnavi/motionid/runs/e1
python -m motionid.cli eval-e1 /mnt/disk1/vaishnavi/motionid/runs/e1/best.pt --split test \
  --json /mnt/disk1/vaishnavi/motionid/runs/e1/test.json
```

## E2 frozen style embeddings

EMAGE FGD encoder (`AESKConv_240_100`) used frozen as a verifier on the same speaker-disjoint split. ZeroEGGS / PersonaGest weights were not on this machine.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m motionid.cli eval-e2 --out /mnt/disk1/vaishnavi/motionid/runs/e2
```

## E3 enrolment vs N

One clip enrolled per person; remaining clips are probes. Rank-1 identification as gallery size N grows (chance = 1/N). Uses held-out people only.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m motionid.cli eval-e3 --out /mnt/disk1/vaishnavi/motionid/runs/e3
```

## E4 real vs generated

EMAGE audio-to-motion on held-out test wavs (eval only). Frozen E1 embeddings.

```bash
# PantoMatrix env: generate npz
/mnt/disk1/sai/explore_emage/PantoMatrix/emage/bin/python /home/vaishnavi/MotionID/scripts/generate_emage_split.py --split test

export CUDA_VISIBLE_DEVICES=0
python -m motionid.cli eval-e4 --out /mnt/disk1/vaishnavi/motionid/runs/e4
```
