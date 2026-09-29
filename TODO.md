# MotionID next steps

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
- [ ] Baseline with time removed (per-window mean/std of joints only)
- [ ] Baseline with shuffled frame order
- [ ] Compare to E1; write down whether identity is posture or dynamics

## 4. Fair generated-motion test (E4 redo)
- [ ] Generate EMAGE with each person's own speaker id
- [ ] Re-run real vs generated verification

## 5. Close the real-vs-generated gap
- [ ] Add adversarial domain/content head (GRL) to E1
- [ ] Target: domain probe AUC near 0.5 with identity EER not worse

## 6. Cross-session test
- [ ] Get UDIVA (or similar multi-session data), run same pipeline
- [ ] Same-person, different-session verification
