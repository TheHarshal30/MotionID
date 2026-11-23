# MotionID Stage 1 — final results (23 Nov 2026)

All numbers come from the GPU server (`/home/vaishnavi/MotionID`, branch `step3-time-ablations`; nothing pushed).
Result files live under `/mnt/disk1/vaishnavi/motionid/runs/`. Per-fold numbers for charts are in
[`results/per_fold.csv`](results/per_fold.csv) (one row per group × method × metric × fold, with its source file).
[`results/summary.json`](results/summary.json) has the means, the single-split numbers and a source path for each.
Regenerate both with `python scripts/collect_results.py`.

## In plain language

- **People can be recognised from motion alone.** On speakers never seen in training, a same-person / different-person
  check makes about **5% equal errors** (5-fold EER 0.053 ± 0.036; chance 50%).
- **Almost all of that identity is habitual posture, not movement.**
  - A model that only sees each 3 s window's *average pose* does as well as the full-motion model, and shuffling
    frame order changes nothing.
  - Models that see *only movement* still beat chance by a wide margin (EER ≈ 0.15) but are about 3× worse.
  - Adding movement to posture does not help.
- **A simple linear model beats the neural network.** Linear discriminant analysis (LDA) on per-joint average position
  and spread gets EER **0.036 ± 0.025**, better than the ST-GCN (E1). Identity is spread over the whole body:
  no single body part matters much on its own.
- **We found and fixed a body-shape leak.**
  - Bone lengths were already equalised, but joint positions came from each person's own body shape, so bone
    *directions* still encoded shape (2–4° typical, up to 12°).
  - A linear probe could identify people perfectly from that alone. The probe that only checks bone lengths could not see it.
  - Everything is now computed on one shared mean body, and the probe checks bone directions too.
- **The generated-motion test (E4) had a hidden cause.**
  - The released EMAGE model was trained on **one BEAT2 speaker (speaker 2, "scott")**.
  - Every generated clip, whoever's audio drives it, is recognised by our model as scott (100% of clips, also with a
    model that never saw scott).
  - So "real vs generated identity matching" is at chance because the generator only produces scott's style.
  - Our encoder also separates real from generated motion almost perfectly (domain AUC 0.96–1.00). Two kinds of
    adversarial training (gradient reversal) did not remove that.

## 1. Setup (what "official" means)

| Item | Value |
|---|---|
| Data | BEAT2 English v2.0.0, `smplxflame_30`, 25 speakers, 1,620 clips, 120,791 canonical windows (3 s, stride 1.5 s, 22 body joints) |
| Body | SMPL-X forward kinematics with the **mean body (betas = 0)**, then strip root translation/yaw and retarget to a fixed canonical skeleton |
| Splits | Single split (seed 0): train 17 / val 4 (3, 7, 28, 30) / test 4 (5, 12, 13, 23) speakers. 5-fold: 5 test speakers per fold, 3 val speakers drawn from the rest; every speaker is tested exactly once |
| Trials | Clip embedding = mean of window embeddings; cosine; all clip pairs except same-content; EER / AUC |
| E1 | Small ST-GCN, 128-D, InfoNCE (same speaker, different clip), 20 epochs × 200 steps, AdamW 3e-4, no augmentation |
| Checkpoint rule | **Per fold, the epoch with the lowest val EER (val speakers only, never test).** Last-epoch numbers are shown alongside |
| Seeds | E1 5-fold run with 3 training seeds on the same folds; headline = mean over seeds |

## 2. Final numbers

### Morphology probe (25 speakers, chance 0.040) — `processed/probe_beat2.json`

| Check | Official (mean body) | Old pipeline (person betas) — `processed/probe_beat2_person_betas.json` |
|---|---|---|
| Bone lengths, raw (before canonicalization) | 1.000 (morphology present) | 1.000 |
| Bone lengths, person-betas FK + canonicalize | 0.039 | 0.039 |
| Bone lengths, pipeline output | 0.039 | 0.039 |
| **Rest-pose bone directions** (new check) | **0.022 → pass** | **1.000 → fail** (shape leak) |

### Verification, 5-fold speaker-disjoint (test EER, mean ± std over folds)

| Method | EER | AUC | Source |
|---|---|---|---|
| **E1, val-selected checkpoint, mean of 3 seeds** | **0.053 ± 0.036** (seed means 0.055 / 0.054 / 0.051) | — | `runs/kfold{,_seed1,_seed2}/reeval_best.json` |
| E1, last epoch, mean of 3 seeds | 0.062 ± 0.038 (seed means 0.065 / 0.065 / 0.056) | 0.979 ± 0.022 (seed 0) | `runs/kfold{,_seed1,_seed2}/summary.json` |
| **LDA on joint mean + std (no network)** | **0.036 ± 0.025** | 0.993 ± 0.006 | `runs/kfold_stats/summary.json` |
| LDA on joint mean only | 0.041 ± 0.022 | 0.989 ± 0.008 | same |
| z-scored cosine on joint mean (no training) | 0.088 ± 0.030 | 0.970 ± 0.017 | same |
| EMAGE FGD encoder, frozen | 0.096 ± 0.044 | 0.941 ± 0.034 | `runs/kfold/summary.json` |
| Mean 6D pose | 0.143 ± 0.053 | 0.907 ± 0.048 | same |

### Single split (4 test speakers; noisy)

| Experiment | Result | Source |
|---|---|---|
| E1 test, last epoch | AUC 0.970, EER 0.090 (speaker bootstrap 0.082 ± 0.056, 95% CI 0–0.165) | `runs/e1/test.json` |
| E1 test, val-selected (epoch 15) | AUC 0.960, EER 0.102 (bootstrap 0.077 ± 0.050) | `runs/e1/test_best.json` |
| E1 val (4 speakers), last epoch | AUC 0.990, EER 0.053 | `runs/e1/val.json` |
| E2 EMAGE / mean 6D pose (test) | AUC 0.929 / 0.916, EER 0.125 / 0.147 | `runs/e2/summary.json` |
| E3 rank-1, enrol 1 clip, N = 4 (test) | E1 93.2 ± 5.0%, EMAGE 94.5 ± 6.1%, mean pose 93.3 ± 6.6% (chance 25%) | `runs/e3/summary.json` |
| E3 rank-1, N = 8 (val + test) | E1 88.5 ± 3.3%, EMAGE 91.2 ± 4.0%, mean pose 89.6 ± 5.1% (chance 12.5%) | same |
| E4 test, E1 last epoch | real–real 0.970 / 0.090; gen–gen 0.805 / 0.260; **real–gen AUC 0.496**; **domain AUC 1.000** | `runs/e4_default_id/summary.json` |

E2 used only EMAGE: ZeroEGGS and PersonaGest weights are not on the server.

### Generated motion (E4), 5-fold — EMAGE clips for all 1,620 real clips (audio of each clip, default speaker id)

| Model | Real–real EER | Gen–gen EER | Real–gen AUC | Domain AUC (target 0.5) | Source |
|---|---|---|---|---|---|
| E1 (seed 0, last epoch) | 0.065 ± 0.041 | 0.310 ± 0.045 | 0.560 ± 0.041 | **0.959 ± 0.058** | `runs/e4_kfold_e1/summary.json` |
| E1 + gradient reversal v1, λ = 0.3 | 0.064 ± 0.060 | 0.279 ± 0.048 | 0.562 ± 0.051 | 0.997 ± 0.008 | `runs/grl_kfold_l03/e4/summary.json` |
| E1 + gradient reversal v1, λ = 1.0 | 0.044 ± 0.037 | 0.292 ± 0.057 | 0.536 ± 0.069 | 0.997 ± 0.007 | `runs/grl_kfold_l1/e4/summary.json` |
| E1 + gradient reversal v2, λ = 1.0 | 0.074 ± 0.041 | 0.290 ± 0.059 | 0.559 ± 0.058 | 0.979 ± 0.033 | `runs/grl_v2_l1/e4/summary.json` |
| E1 + gradient reversal v2, λ = 3.0 | 0.058 ± 0.033 | 0.288 ± 0.056 | 0.565 ± 0.059 | 0.956 ± 0.066 | `runs/grl_v2_l3/e4/summary.json` |

The adversary only ever sees generated motion of each fold's **train** speakers; test speakers' generated clips are
eval-only.

- **v1** is window-level, with a 1/3-real batch and a small head.
- **v2** uses balanced batches of clip-level samples (mean of 4 windows, as in evaluation), a 2-layer head and a 5× head learning rate.

**Whose identity does EMAGE motion carry?** (`runs/e4_whose_identity*/summary.json`) For every generated clip whose
audio speaker is not scott, we find the nearest real-speaker centroid among all 25 speakers:

| Encoder | Nearest = scott (speaker 2) | Nearest = audio speaker | Mean cosine to scott / to audio speaker |
|---|---|---|---|
| E1 single split (scott in training) | **100%** | 0% | 0.976 / 0.043 |
| E1 fold 5 (**scott held out**) | **100%** | 0% | 0.953 / 0.134 |

Chance is 4%. The released `H-Liu1997/emage_audio` checkpoint has `speaker_dims = 1`, and PantoMatrix lists it as
trained on "English (Speaker 2)". It cannot be conditioned on the real speaker, so true-speaker regeneration
(the original plan) is impossible with this checkpoint.

## 3. Ablations (5-fold test EER, mean ± std over folds, seed 0)

| Variant | Last epoch | Val-selected | Note |
|---|---|---|---|
| E1 full motion | 0.065 ± 0.041 | 0.055 ± 0.036 | reference |
| E1 posture only (each window = its mean pose) | 0.055 ± 0.056 | 0.066 ± 0.038 | no loss |
| E1 shuffled frame order | 0.051 ± 0.038 | 0.078 ± 0.036 | order irrelevant |
| E1 movement only (window mean pose subtracted) | 0.158 ± 0.066 | 0.152 ± 0.050 | ~3× worse |
| E1 movement only (velocity) | 0.148 ± 0.079 | 0.152 ± 0.058 | ~3× worse |
| Fusion E1 full + LDA | 0.038 ± 0.029 | — | ≈ LDA alone |
| Fusion E1 posture-only + LDA | 0.035 ± 0.035 | — | ≈ LDA alone |
| Fusion E1 movement-only + LDA (centered / velocity) | 0.048 ± 0.041 / 0.054 ± 0.042 | — | movement *hurts* |
| LDA, one body part only (torso / head-neck / L arm / R arm / legs) | 0.078 / 0.070 / 0.084 / 0.082 / 0.077 | — | any part alone is weaker |
| LDA, drop one body part (same order) | 0.033 / 0.041 / 0.040 / 0.043 / 0.040 | — | no part is essential |
| *Old pipeline (person betas):* E1 full | 0.040 ± 0.030 | 0.047 ± 0.030 | `runs_archive/kfold` |
| *Old pipeline:* LDA joint mean + std | 0.021 ± 0.007 | — | inflated by shape leak |

Sources:
- `runs/kfold_{static,shuffle,centered,velocity}/{summary,reeval_best}.json`
- `runs/posture_analysis/summary.json` (fusion uses last-epoch embeddings; label-free z-normalised score average)
- `runs_archive/*` (person-betas data)

## 4. Why did mean-body E1 give 0.038 earlier and 0.065 now?

Data and config were identical: the two builds are bit-identical on 40 random clips, with the same hyperparameters,
no augmentation and the same fold seeds. Two things differ:

1. **Checkpoint.** The 0.038 is the val-selected `best.pt`; 0.065 is the last epoch. The same choices on the official
   run give 0.055 (val-selected) and 0.065 (last).
2. **Run-to-run randomness.** GPU training is not bit-reproducible. Under the same rule, the two runs differ by
   ≈ 0.017 (0.038 vs 0.055, val-selected) or ≈ 0.010 (0.055 vs 0.065, last epoch). Two extra training seeds give seed
   means of 0.055 / 0.054 / 0.051 (val-selected) and 0.065 / 0.065 / 0.056 (last). The earlier 0.038 was a lucky run.

**Fair number: 0.053 ± 0.036.** That is the val-selected checkpoint (val speakers only), averaged over 3 seeds. The
"use the last epoch" rule recorded in `TODO.md` step 2 was chosen after looking at test-fold curves, so it is not
strictly test-blind. We report it as secondary (0.062 ± 0.038). The fold-to-fold spread (± 0.036) is about 7× the
seed spread (± 0.005), so which 5 people are in the test fold dominates.

## 5. What worked and what didn't

**Worked**
- Canonicalization now removes body shape completely, including bone directions. The new rest-pose probe catches the
  leak that the bone-length probe missed.
- Open-set verification on unseen speakers works well (EER ≈ 0.04–0.06), and the step-3 ablations are a clear,
  reproducible decomposition: posture dominates.
- The whose-identity test explains E4 cleanly.

**Didn't work**
- The ST-GCN does not beat a linear posture baseline.
- Movement-only signals do not add to posture.
- Gradient-reversal domain adaptation did not make embeddings domain-invariant. v1 failed (head collapsed to the batch prior;
  clip-level averaging re-exposes per-window offsets). v2 fixed both issues, and its head really was at chance in
  training (≈ 0.51–0.54 on balanced batches), yet a fresh linear probe on held-out speakers still separates real from
  generated (AUC 0.96–0.98). The adversary hides the domain from itself, not from other classifiers. Real–real
  verification was not harmed (0.044–0.074 EER, within fold noise).
- True-speaker EMAGE conditioning is impossible with the released checkpoint.

## 6. Honest limitations

- **25 speakers.** Each fold tests 5 people and the single split tests 4, so confidence intervals are wide (fold std
  ≈ 0.04 EER). Bootstrap and fold spreads are reported, but differences under ~0.02 EER should not be read as real.
- **One recording setting.** BEAT2 is studio data, one session style per speaker. "Posture" identity may partly be
  session habit, such as stance on that day. A cross-session dataset (UDIVA) is needed before calling it a biometric.
- **EMAGE saw BEAT speakers.** The EMAGE FGD encoder (E2 baseline) was trained on BEAT, possibly including our test
  speakers, so its verification numbers are optimistic. The EMAGE generator was trained on speaker 2 only.
- **Validation sets are 3–4 speakers.** Val EER is noisy (it often bottoms out in early epochs), which is why
  checkpoint choice moves results by ~0.01.
- **Body only.** 22 body joints; fingers (SMPL-X 55-joint hands), face and audio are not used.
- **Domain probe** uses clip embeddings with speaker-grouped CV; real–gen identity is bounded by the generator
  producing one style.

## 7. Recommended next steps

1. **Cross-session test** (UDIVA or similar): does posture identity survive a new day / setting?
2. **Make the linear posture baseline the bar to beat.** Try encoders that model posture distribution explicitly
   (e.g. joint mean/covariance features) plus residual dynamics, with **hands (55 joints)**, where movement may matter more.
3. **Identity-conditioned generators.** Retrain or obtain a multi-speaker gesture model (EMAGE multi-speaker, or
   other BEAT2 models with speaker embeddings) before re-running E4. Real–gen matching is meaningless while the
   generator outputs one style.
4. **Domain gap.** Characterise *what* separates EMAGE from real motion (velocity spectrum, foot contact, jitter)
   rather than adversarially hiding it.
5. **Variance control.** Report repeated k-fold (several fold seeds) × training seeds; 25 speakers make single runs
   unreliable.

## Reproduce

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate /home/vaishnavi/envs/motionid
cd /home/vaishnavi/MotionID
python -m motionid.cli prepare-beat2                      # mean-body FK (default)
python -m motionid.cli beat2-probe --json /mnt/disk1/vaishnavi/motionid/processed/probe_beat2.json
python -m motionid.cli train-e1 && python -m motionid.cli eval-e1 /mnt/disk1/vaishnavi/motionid/runs/e1/last.pt --split test
python -m motionid.cli kfold [--train-seed N] [--input-mode static|shuffle|centered|velocity]
python -m motionid.cli kfold-reeval <kfold dirs> --checkpoint best
python -m motionid.cli kfold-stats && python -m motionid.cli posture-analysis
# EMAGE generation runs in the isolated venv (transformers 4.49):
/mnt/disk1/vaishnavi/motionid/envs/emage-gen/bin/python scripts/generate_emage_split.py --split all --shard 0 --num-shards 2
python -m motionid.cli e4-kfold && python -m motionid.cli e4-whose-identity && python -m motionid.cli grl-kfold [--clip-windows 4 ...]
python scripts/collect_results.py
```
Job scripts and logs: `/mnt/disk1/vaishnavi/motionid/jobs/`, `/mnt/disk1/vaishnavi/motionid/logs/official/`.
