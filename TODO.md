# MotionID next steps

Work top to bottom. Tick each item when done and note the result.

## 0. Housekeeping
- [x] `git init`, first commit (code + docs, no data)
- [x] Update README (E1–E4 are done, not "next")
- [x] Make data/run paths configurable (MOTIONID_BEAT2_ROOT, MOTIONID_PROCESSED, MOTIONID_RUNS; SMPL-X and EMAGE paths still hardcoded)

## 1. Reliable numbers (k-fold, speaker-disjoint)
- [ ] Build K speaker-disjoint folds over all 25 speakers (e.g. 5 folds of 5)
- [ ] Train E1 per fold, evaluate on the held-out fold
- [ ] Evaluate EMAGE and mean-pose baselines on the same folds
- [ ] Report mean ± std EER/AUC across folds
- [ ] Extend E3 (enrol vs N) to larger N using pooled held-out folds

## 2. Fix overfitting in E1
- [ ] Add augmentation (noise, speed change, mirroring)
- [ ] Add dropout / stronger weight decay
- [ ] Choose checkpoint by cross-validated EER, not the 4-person val set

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
