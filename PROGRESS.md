# MotionID Stage 1 — what we have done

This note is a full record of Stage 1 work on the GPU server (`/home/vaishnavi/MotionID`), through 21 September 2026. It is written so someone can understand the goal, the pipeline, the experiments, the numbers, and what is still left.

---

## 1. What this project is trying to do

**MotionID** asks: can you tell *who someone is from how they move*, without looking at their face, clothes, body shape, or voice?

Stage 1 is a **verifier**, not a name classifier.

- **Input:** two motion clips.
- **Output:** a score for “same person vs different person.”
- **Open-set:** the people at test time were never seen in training. We do not pick among a fixed list of names. We compare embeddings with cosine similarity and report **EER**, **AUC**, and a **DET** curve (false accept vs false reject).

The system is supposed to ignore:

- *what* they are doing (the sentence / gesture content),
- *body shape* (height, limb lengths),
- camera / session,
- later, *real vs generated* artifacts.

It is **not** a GAN critic and **not** a closed-set speaker ID network. Training so far is **real motion vs real motion only**. Generated motion is reserved for a later eval (E4). Audio and pixels are out of scope.

---

## 2. How to read the metrics (plain language)

| Metric | Meaning |
|---|---|
| **AUC** | If you pick one same-person pair and one different-person pair, how often does the same-person pair get the higher score? 0.5 is chance, 1.0 is perfect. |
| **EER** | The error rate where false matches and missed matches are equal. **Lower is better.** 0.50 is chance for a balanced two-class problem; 0.13 means about 13% errors at that operating point. |
| **Chance (probe)** | For a K-way linear probe, guessing is `1/K`. |
| **Rank-1 (E3)** | Among N enrolled people, how often is the true person the nearest embedding? Guessing is `1/N`. |

**Positives** are always *same person, different clip* (different sentence / take). Pairing two windows from the same clip would teach “this gesture,” not “this person.”

---

## 3. Machine, data, and where files live

**Server:** ThinkStation P920, user `vaishnavi`, 2× RTX 2080 Ti (11 GB). Use one GPU: `CUDA_VISIBLE_DEVICES=0`.

**Env:**

```bash
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate /home/vaishnavi/envs/motionid
cd /home/vaishnavi/MotionID
```

PyTorch **2.5.1+cu121** is installed in that env (needed for E1–E3).

**Do not** copy BEAT2 onto `/` or the NAS. Read it in place.

| What | Path |
|---|---|
| Code (source of truth) | `/home/vaishnavi/MotionID` |
| BEAT2 English v2.0.0 | `/mnt/disk1/sai/BEAT2/beat_english_v2.0.0` |
| SMPL-X 2020 neutral model | `/mnt/disk1/sai/GestureSyn/emage_evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz` |
| Canonical windows, splits, pairs | `/mnt/disk1/vaishnavi/motionid/processed/` |
| Training / eval runs | `/mnt/disk1/vaishnavi/motionid/runs/` |

BEAT2 motion files are `smplxflame_30/{speakerId}_{name}_....npz` with `poses` `(T, 165)`, `trans` `(T, 3)`, `betas` `(300,)`, 30 fps, ~**25 speakers**, **1620** clips.

The official `train_test_split.csv` splits **clips**, not people. The same person appears in train, val, and test. **We did not use it.** We built a speaker-disjoint split instead.

---

## 4. Design rules we actually followed

1. Open-set verification (cosine → EER/AUC), not closed-set accuracy, except E3 which is a separate 1:N identification experiment.
2. Same-person positives must be **different content**.
3. A shared canonical body is required. After retargeting, a linear probe on bone lengths must fall to chance.
4. Identity split is speaker-disjoint.
5. No training on generated vs real yet.
6. Small ST-GCN, modest batches (about 32 windows = 16 speaker pairs).

---

## 5. Timeline of what was built

### W1 — pose canonicalization (already there)

This was in the repo before the BEAT2 work. It does **not** recognize people. It only puts motion into a shared body frame.

Pipeline:

1. Joint positions `(T, J, 3)` (22 body joints by default).
2. Subtract pelvis translation (person no longer walks around the room).
3. Rotate so they face +Z (yaw stripped).
4. Keep bone *directions*, replace bone *lengths* with a fixed mean SMPL-X skeleton (body shape removed).
5. Cut **3 second** windows (90 frames at 30 fps, stride 45), drop near-static windows.

**Synthetic check (8 fake people with different heights/limbs, same motions):**

- Before: accuracy **1.00** (chance 0.125) — bone lengths *are* identity.
- After: accuracy **~0.11** (chance 0.125) — morphology gone.

Code: `motionid/skeleton.py`, `canonicalize.py`, `windows.py`, `pipeline.py`, `probe.py`, `synth.py`.

---

### W2 — BEAT2 → joints → canonical windows

BEAT2 stores **axis-angle poses**, not joints. We found SMPL-X 2020 on disk and wrote **numpy** forward kinematics (no extra PyTorch install at that step).

What we did:

1. **FK:** `poses` + `trans` + person `betas` → joints `(T, 22, 3)`. Body joints match official `smplx` to ~1e-7. Person-specific bone lengths are still present at this stage (needed so the probe can see morphology *before* canonicalize).
2. **Canonicalize + window** as in W1.
3. **Speaker-disjoint split** (seed 0): 17 train / 4 val / 4 test speakers.
4. **Pair mining:** same speaker, different clip.
5. **Bone-length probe on real BEAT2.**

**Real-data probe (25 people, 1200 windows):**

| | Accuracy | Chance |
|---|---|---|
| Before canonicalize | **1.000** | 0.040 |
| After canonicalize | **0.039** | 0.040 |

Pass: morphology is recoverable before retarget and stripped after. If “after” had stayed high, FK/retarget would have been wrong.

**Processed set:**

| Split | Speakers | Clips | Windows |
|---|---|---|---|
| Train | 17 people: 1, 2, 4, 6, 9, 10, 11, 15–18, 20–22, 24, 25, 27 | 1164 | 87,139 |
| Val | 4 people: 3, 7, 28, 30 | 326 | 23,664 |
| Test | 4 people: 5, 12, 13, 23 | 130 | 9,976 |
| **Total** | 25 | **1620** | **120,779** |

Pair counts: train 56,549 pos/neg; val 17,826; test 2,049. No empty clips.

**Outputs:** `/mnt/disk1/vaishnavi/motionid/processed/` — `manifest.json`, `splits.json`, `windows/{split}/*.npz`, `pairs/*.npz`, `probe_beat2.json`.

**CLI:** `python -m motionid.cli prepare-beat2` and `beat2-probe`.

**Code:** `motionid/smplx_fk.py`, `beat2.py`, `pairs.py`.

---

### E1 — train an identity encoder (W3)

A **small ST-GCN** maps a canonical window `(90, 22, 3)` to a **128-D L2-normalized** embedding.

- Graph: SMPL-X 22-joint tree, 3 ST-GCN partitions (self / toward root / away from root).
- Training: **InfoNCE / NT-Xent**. Each batch is 16 people × 2 windows from **different clips**. Pull those two together, push other people apart. Temperature 0.07. AdamW 3e-4. 20 epochs × 200 steps. GPU 0.
- Clip embedding at eval: average window embeddings, then L2-normalize.
- Protocol: all clip pairs except same-content; cosine; identity-disjoint val/test; speaker-level bootstrap on EER.

**Training behaviour:** validation was best at **epoch 2**, then overfit (train loss kept falling, val EER rose). We evaluate **`best.pt`**, not the last epoch.

| Epoch | Train loss | Val EER | Val AUC |
|---|---|---|---|
| 1 | 0.80 | 0.058 | 0.992 |
| **2 (best)** | 0.27 | **0.001** | **1.000** |
| 20 (last) | 0.005 | 0.125 | 0.961 |

**Held-out results (use these, especially test):**

| Split | AUC | EER | Bootstrap EER | Trials |
|---|---|---|---|---|
| Val (4 people; optimistic) | 1.000 | 0.001 | 0.001 ± 0.001 | 17,826 pos / 35,149 neg |
| **Test (4 never-seen people)** | **0.927** | **0.128** | **0.130 ± 0.071** | 2,049 pos / 6,336 neg |

Val looks almost perfect because that set is small and two people have a lot of data (130 clips each). **Test EER ≈ 13%** is the honest Stage-1 number: better than chance, not solved. The bootstrap interval is wide because there are only four test speakers.

**Outputs:** `/mnt/disk1/vaishnavi/motionid/runs/e1/` — `best.pt`, `last.pt`, `history.json`, `val.json`, `test.json`.

**CLI:** `train-e1`, `eval-e1`.

**Code:** `motionid/encoder.py`, `graph.py`, `data.py`, `metrics.py`, `e1.py`.

ArcFace was **not** added. InfoNCE is the E1 baseline.

---

### E2 — frozen style embeddings as verifiers

Question: if we **do not train** an identity network, and we only take a frozen “style” encoder from gesture research, does identity already sit in that vector?

**What we found on disk**

- **EMAGE FGD encoder** (`VAESKConv` / `AESKConv_240_100.bin`) — used. Input is 6D SMPL-X pose `(T, 330)`, not our canonical joints. Mean-pool the latent over time → unit vector.
- **ZeroEGGS** and **PersonaGest** — **no weights on this machine**, skipped.
- Extra control: **mean 6D pose** (average pose of the clip, no neural net).

Same speaker-disjoint clips as E1. No fine-tuning.

**Test (same 4 held-out people as E1):**

| Method | What it is | AUC | EER |
|---|---|---|---|
| **E1** | Our ST-GCN, trained for identity | 0.927 | **0.128** |
| **EMAGE** | Frozen FGD encoder | 0.929 | **0.125** |
| **pose6d_mean** | Average pose only | 0.916 | 0.147 |

On test, frozen EMAGE and E1 are **essentially tied**. Average pose is weaker but still far above chance: a lot of “who is this” is already in typical posture / movement statistics.

Val is kinder to E1 (EER 0.001 vs EMAGE 0.103) because E1 overfit val. Test is the fair comparison.

**Caveat:** EMAGE’s FGD encoder was trained as a motion autoencoder on BEAT. It may have **seen these people before** as reconstruction data. E1 was trained with those people held out. Treat EMAGE as a strong frozen baseline, not a perfectly matched identity-disjoint encoder.

**Outputs:** `/mnt/disk1/vaishnavi/motionid/runs/e2/` — `summary.json` and `*_emb.npz` files.

**CLI:** `eval-e2`.

**Code:** `motionid/e2.py`, `rot6d.py`.

---

### E3 — enrol one clip vs N people (identification)

E1/E2 ask “same person?” (1:1). E3 asks “**which of these N enrolled people is this?**” (1:N).

**Protocol**

- Enrol **one clip** per person (gallery).
- Remaining clips of those people are probes (always a **different clip**).
- Predict the gallery embedding with highest cosine.
- Repeat 200 random enrolment choices.
- **Rank-1** (macro: each person weighted equally). Chance = **1/N**.
- Two pools, both unseen in E1 training:
  - **test:** 4 speakers,
  - **eval8:** val + test = 8 speakers (larger N curve; still identity-disjoint from train).

**Test pool (4 people), rank-1 macro**

| N | Chance | E1 | EMAGE | mean pose |
|---|---|---|---|---|
| 2 | 50% | 94.8% | 96.9% | 96.3% |
| 3 | 33% | 92.4% | 95.4% | 94.5% |
| 4 | 25% | **90.8%** | **94.5%** | 93.3% |

**Eval8 (8 people), rank-1 macro**

| N | Chance | E1 | EMAGE | mean pose |
|---|---|---|---|---|
| 2 | 50% | 97.6% | 95.2% | 94.2% |
| 4 | 25% | 95.6% | 94.2% | 92.6% |
| 8 | 12.5% | **92.7%** | **91.2%** | 89.6% |

Accuracy drops slowly as N grows and stays far above chance. This is a **small-N** curve (4–8 people), not a 100-person gallery. EMAGE is a bit ahead on the tiny 4-person test set; E1 is a bit ahead when N=8.

**Outputs:** `/mnt/disk1/vaishnavi/motionid/runs/e3/summary.json`.

**CLI:** `eval-e3`.

**Code:** `motionid/e3.py`.

---

## 6. Bottom line in one page

We can:

1. Convert BEAT2 SMPL-X files to joints without copying the dataset.
2. Strip walking, facing, and **body shape** so a bone-length classifier cannot recover who someone is.
3. Train a small motion network so that **unseen people** still match themselves across different clips (test **AUC 0.93, EER 0.13**).
4. Show that a **frozen EMAGE** encoder does about as well on that same test set, and even a **mean pose** vector is surprisingly informative.
5. Enrol one clip and identify among a handful of held-out people at ~**91–93%** rank-1 vs 12.5–25% chance.

We cannot yet claim a finished biometric: four test speakers, val overfit, no cross-session dataset (UDIVA), no generated-motion check, no ArcFace, no ZeroEGGS/PersonaGest.

---

## 7. Code map and how to rerun

Tests: `python -m pytest -q` — **25 passing** when E3 landed.

| Command | What it does |
|---|---|
| `python -m motionid.cli synth-probe` | W1 synthetic morphology check |
| `python -m motionid.cli beat2-probe` | W2 real BEAT2 bone-length probe |
| `python -m motionid.cli prepare-beat2` | W2 full conversion + splits + pairs |
| `python -m motionid.cli train-e1` | Train ST-GCN |
| `python -m motionid.cli eval-e1 …/best.pt --split test` | E1 verification |
| `python -m motionid.cli eval-e2` | Frozen EMAGE + mean-pose verification |
| `python -m motionid.cli eval-e3` | Enrol vs N |

Main modules: `smplx_fk.py`, `beat2.py`, `pairs.py`, `encoder.py`, `e1.py`, `e2.py`, `e3.py`, `metrics.py`.

---

## 8. What we deliberately did not do

- Train on generated vs original motion or video.
- Pixel / appearance models.
- Audio-conditioned identity.
- Use `train_test_split.csv` as the identity protocol.
- Copy BEAT2 into `~/MotionID`.
- ArcFace (optional extra after InfoNCE).
- Content GRL.

---

## 9. What is next

Named experiments in the handoff were **E1–E4**.

| Experiment | Status |
|---|---|
| **E1** identity encoder | Done |
| **E2** frozen style embeddings | Done for EMAGE; ZeroEGGS / PersonaGest skipped (no weights) |
| **E3** enrolment vs N | Done |
| **E4** real → generated + domain probe (`AUC_domain ≈ 0.5`) | **Done (fails the 0.5 target)** |

**E4 result (test, 130 real + 130 EMAGE-generated clips, frozen E1):**

| Pairing | AUC | EER |
|---|---|---|
| Real–real | 0.927 | 0.128 |
| Generated–generated | 0.811 | 0.252 |
| **Real–generated** | **0.500** | **0.507** |

Domain probe (linear classifier on embeddings, speaker-grouped CV): **AUC 0.985** (target ~0.5). The encoder **easily tells real from generated**. Identity does **not** transfer from a real clip to EMAGE motion of the same person’s audio (real–gen is chance). EMAGE inference used a default speaker id, so generated motion is audio-driven, not identity-conditioned.

Generated files: `/mnt/disk1/vaishnavi/motionid/generated/emage/npz/`. Results: `/mnt/disk1/vaishnavi/motionid/runs/e4/`.

After that (not numbered as E’s): content GRL (now that E1 exists and E4 shows a domain leak), UDIVA, ArcFace, ZeroEGGS/PersonaGest if weights appear.

---

## 10. Honest caveats (for us and for the paper)

1. **Test N is 4 people.** EER bootstrap 0.13 ± 0.07 is noisy. Do not over-sell a single EER.
2. **Val is not a trustworthy leaderboard** for E1 (near-zero EER, then overfit).
3. **E1 vs EMAGE on test is a tie**, not a win. EMAGE may have seen BEAT identities during autoencoder pretraining.
4. **Mean pose already leaks identity.** Canonicalization removes *bone lengths*, not habitual joint angles or timing. That is expected, but it means “style” and “identity” are entangled.
5. **E3 galleries are tiny.** Rank-1 at N=8 does not predict N=100.
6. **No session gap.** BEAT2 takes of the same speaker are similar recording conditions. UDIVA is the later persistence test.
7. **Generated-motion eval (E4):** real–gen identity is chance; a domain probe on embeddings gets AUC 0.98. The encoder currently leaks “real vs EMAGE,” which is the opposite of the Stage 1 `AUC_domain ≈ 0.5` goal. Content GRL is the planned follow-up.
