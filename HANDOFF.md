# MotionID Stage 1 — agent handoff

Work **on the GPU server**. This directory is the working tree:

`/home/vaishnavi/MotionID`

Do not treat the laptop copy as source of truth unless the user says otherwise.

## What this project is

**MotionID:** recognize a person from **how they move**, not how they look.

**Stage 1 goal:** a discriminator that takes two motion clips and scores whether they are the same person (open-set verification). It must ignore action, body shape, camera/session, and real-vs-generated artifacts.

This is a **verifier**, not a K-way speaker classifier, and not a GAN critic. Train on **real–real** pairs first. Never train on generated-vs-real pairs until a real-only baseline exists.

## Machine

- Host: `mpl-ThinkStation-P920` (user `vaishnavi`)
- GPUs: 2× RTX 2080 Ti, 11 GB each, driver CUDA 12.3
- Use **one** GPU: `export CUDA_VISIBLE_DEVICES=0` (or 1 if 0 is busy)
- System `nvcc` is 11.5 — ignore it. If you install PyTorch, use a **cu121** wheel to match the driver
- Conda base at `/opt/miniconda3` is **read-only**. Project env:

```bash
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate /home/vaishnavi/envs/motionid
cd /home/vaishnavi/MotionID
```

- Processed outputs / runs: `/mnt/disk1/vaishnavi/motionid/` (`processed/`, `runs/`)
- Home is on `/` (~212 GB free). Do **not** copy BEAT2 onto `/` or the NAS

Long jobs: `tmux new -s motionid`

## What is already built (W1 only)

Pose **canonicalization**, not the identity network.

Pipeline: `(T, J, 3)` joint positions → strip pelvis translation + yaw → retarget bone lengths onto a fixed mean SMPL-X skeleton → cut 3 s windows (drop near-static).

| File | Role |
|---|---|
| `motionid/skeleton.py` | SMPL-X 22/55 joint tree + canonical rest pose |
| `motionid/canonicalize.py` | origin, yaw, bone-length retarget |
| `motionid/windows.py` | temporal windows + energy gate |
| `motionid/pipeline.py` | clip → canonical windows |
| `motionid/probe.py` | linear probe: identity from bone lengths |
| `motionid/synth.py` | fake identities with different body sizes |
| `motionid/cli.py` | `synth-probe`, `canonicalize`, `probe` |
| `tests/` | 6 tests; all passing on this machine |

Sanity check (already verified here):

```text
before canonicalization: accuracy=1.000  chance=0.125
after  canonicalization: accuracy=0.114  chance=0.125
```

```bash
python -m pytest -q
python -m motionid.cli synth-probe
```

Current code expects **joint positions** `(T, J, 3)`, **not** SMPL-X pose vectors.

## Dataset (next: W2)

**BEAT2 English v2.0.0** — already on disk, **read in place**:

`/mnt/disk1/sai/BEAT2/beat_english_v2.0.0`

Do not copy it. Do not use `/mnt/disk1/rittik/beat_english_v0.2.1`.

Motion files: `smplxflame_30/{id}_{name}_{...}.npz`

Example keys from `1_wayne_0_1_1.npz`:

- `poses` `(T, 165)` float32 — SMPL-X axis-angle (55 joints × 3)
- `trans` `(T, 3)`
- `betas` `(300,)` body shape — **do not use as identity**; canonicalization must remove morphology
- `expressions` `(T, 100)` — face; Stage 1 body/hands first
- `mocap_frame_rate` 30
- `gender`, `model`

Filename speaker id: `{speaker_id}_{name}_...` e.g. `10_kieks_...` → speaker **10 / kieks**. ~25 speakers.

`train_test_split.csv` splits **clips**, not people. The same speaker appears in train, val, and test. **Do not use this CSV as the identity-verification split.** Build an **identity-disjoint** split (no speaker in both train and eval).

UDIVA is later (persistence across sessions). Not required for the next step.

Audio/text exist (`wave16k`, `textgrid`) — **do not feed audio into the discriminator**. Motion only.

## Critical design rules

1. Open-set: embed a clip → cosine similarity → EER/AUC/DET. Not closed-set accuracy.
2. Positives = **same person, different content** (different clip/sentence). Same-gesture duplicates teach action, not identity.
3. Canonical shared body is required (Dobs-style). Probe on bone lengths must fail after retarget.
4. Official BEAT split is the wrong split for this paper.
5. Generated motion is **eval only**, after real–real E1 works. Same pose pipeline for real and generated.
6. 11 GB VRAM: small ST-GCN is fine; keep batches modest (32–64 windows).

## What to build next (in order)

### W2 — BEAT2 → canonical windows (do this first)

1. Convert `poses`+`trans` → joints `(T, J, 3)` via SMPL-X (`smplx` layer, mean/canonical `betas=0` or retarget after FK — either way, **output must not retain person-specific bone lengths**).
2. Reuse `canonicalize` + `window_sequence`.
3. Speaker-disjoint train/val/test. Save lists under `/mnt/disk1/vaishnavi/motionid/processed/`.
4. Pair mining: same-speaker / different-clip positives.
5. Re-run the **bone-length probe on real BEAT2** before vs after canonicalize. Same pass criteria: high before, ~chance after. If after is high, FK/retarget is wrong.

Need `smplx` + model files. Check if they already exist under `/mnt/disk1` before downloading. Do not install huge deps onto `/` without asking.

### W3 — identity encoder

ST-GCN or CTR-GCN → 64–128D L2 embedding. InfoNCE first (same speaker, different content). Then optional ArcFace. Metrics: identity-disjoint EER/AUC/DET with speaker-level bootstrap. This is experiment **E1**.

### Later

E2 frozen style embeddings (ZeroEGGS / EMAGE / PersonaGest) as verifiers. E3 enrolment vs N. E4 real→generated + channel probe (`AUC_domain ≈ 0.5`). Content GRL only after E1 exists.

## Do not do yet

- Train on generated vs original video
- Pixel/appearance models
- Audio-conditioned identity
- Using `train_test_split.csv` as the eval protocol
- Copying BEAT2 into `~/MotionID`

## User

Harshal. Explain in plain language when asked. Prefer working in this server directory. GPU jobs in `tmux`.
