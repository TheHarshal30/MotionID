# MotionID next steps

**Final Stage-1 numbers, ablations and limitations: see [RESULTS.md](RESULTS.md) (23 Nov 2026).**

Work top to bottom. Tick each item when done and note the result.

## 0. Housekeeping
- [x] `git init`, first commit (code + docs, no data)
- [x] Update README (E1–E4 are done, not "next")
- [x] Make data/run paths configurable (MOTIONID_BEAT2_ROOT, MOTIONID_PROCESSED, MOTIONID_RUNS; SMPL-X and EMAGE paths still hardcoded)

## 1. Reliable numbers (k-fold, speaker-disjoint)
- [x] Build K speaker-disjoint folds over all 25 speakers (5 folds of 5, 3 val speakers per fold)
- [x] Train E1 per fold, evaluate on the held-out fold
- [x] Evaluate EMAGE and mean-pose baselines on the same folds
- [x] Report mean ± std EER/AUC across folds: E1 0.048±0.035, EMAGE 0.096±0.044, mean-pose 0.143±0.053 (runs/kfold/summary.json)
- [ ] Extend E3 (enrol vs N) to larger N using pooled held-out folds

## 2. Fix overfitting in E1
Results (5-fold, test EER at epoch 20, mean ± std over folds; runs/kf_*/summary.json):
base 0.046±0.036 · aug (noise+speed) 0.040±0.027 · aug+dropout0.3+wd1e-2 0.058±0.042 · aug+mirror 0.059±0.037.
- [x] Add augmentation (noise, speed change, mirroring) — noise+speed: better in only 3/5 folds, not significant; mirroring hurts
- [x] Add dropout / stronger weight decay — hurts (0.058 vs 0.040)
- [x] Choose checkpoint by validation curve averaged over folds — worse than just using the last epoch (base: epoch 7 → 0.071 vs epoch 20 → 0.046)
- Finding: the "overfitting" was mostly noise from the 3-speaker val set. Mean test EER by epoch is flat to slightly improving through epoch 20. Use the last epoch; keep light augmentation optional.

## 3. What is the model learning?
Results (5-fold speaker-disjoint, test EER mean +- std over folds, best-val checkpoint; runs under
/mnt/disk1/vaishnavi/motionid/runs/{kfold,kfold_static,kfold_shuffle,kfold_stats,b0_*}/summary.json, 23 Nov 2026).
"person betas" = data as built so far; "mean body" = `prepare-beat2 --zero-betas` (processed_betas0).

| Input | person betas | mean body |
|---|---|---|
| E1 full motion | 0.047 +- 0.030 | 0.038 +- 0.029 |
| E1 static (each 3 s window = its mean pose) | 0.048 +- 0.033 | 0.051 +- 0.032 |
| E1 shuffled frame order | 0.069 +- 0.055 | - |
| LDA on per-window joint mean+std (no network) | 0.021 +- 0.007 | 0.036 +- 0.025 |
| LDA on per-window joint mean (no network) | 0.031 +- 0.024 | 0.041 +- 0.022 |
| z-scored cosine, joint mean | 0.067 +- 0.025 | 0.088 +- 0.030 |
| EMAGE / mean 6D pose (reference) | 0.096 / 0.143 | - |

- [x] Baseline with time removed (per-window mean/std of joints only): `kfold-stats`, and `kfold --input-mode static`
- [x] Baseline with shuffled frame order: `kfold --input-mode shuffle`
- [x] Compare to E1; write down whether identity is posture or dynamics
- Finding: identity in E1 is **mostly habitual posture**. Removing all within-window time (static) costs
  nothing measurable; shuffling frames does not help either (slightly worse, driven by one fold). A linear LDA on
  joint mean/std matches or beats the ST-GCN, so E1 is not exploiting dynamics beyond posture statistics.
- Finding: **body-shape leak through bone directions.** Retargeting equalizes bone lengths (bone-length probe
  still passes: 1.000 -> 0.039) but person-betas FK leaves rest-pose bone *directions* person-specific (2-4 deg
  typical, up to 12 deg at spine3; up to 3 cm joint offsets). Linear stats baselines used it (0.021 -> 0.036 with
  mean-body FK); E1 did not (0.047 -> 0.038, within fold noise).
- [x] Make mean-body FK the default for processed data and rerun E1-E4 on it (23 Nov 2026; see RESULTS.md)
- [x] Add a rest-pose / bone-direction probe to the morphology sanity check (`beat2-probe` rest_shape: 0.022 mean body, 1.000 person betas)
- [x] Keep LDA-on-joint-stats as a required baseline in every E1 table (RESULTS.md)

## 4. Fair generated-motion test (E4 redo)
- Note (23 Nov 2026): E4 re-run after the data loss (default speaker id, as before): real-real AUC 0.950 / EER 0.100, gen-gen 0.806 / 0.254, real-gen 0.480 / 0.525 (chance), domain probe AUC 0.969 (target 0.5) -> still fails. EMAGE generation runs in the isolated venv /mnt/disk1/vaishnavi/motionid/envs/emage-gen (transformers 4.49 pinned: cached emage_audio weights are .bin and transformers>=4.50 refuses torch.load with torch 2.5.1).
- [ ] Generate EMAGE with each person's own speaker id
- [ ] Re-run real vs generated verification

## 5. Close the real-vs-generated gap
- [ ] Add adversarial domain/content head (GRL) to E1
- [ ] Target: domain probe AUC near 0.5 with identity EER not worse

## 6. Cross-session test
- [ ] Get UDIVA (or similar multi-session data), run same pipeline
- [ ] Same-person, different-session verification
