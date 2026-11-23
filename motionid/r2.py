"""Round 2 C/D and B-fusion: embedding export, val-weighted late fusion, cross-condition test, paired stats.

All functions work per fold on the same speaker k-folds as ``kfold`` (fold seed = ``seed``).
Neural models: ``export_embeddings`` saves, per fold, val/test clip embeddings and test window embeddings
from the val-selected checkpoint (``best.pt``) or ``last.pt``. Posture models: ``posture-kfold`` saves
per-fold val/test score matrices (``fold{i}_valsel.npz``).
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np

from motionid.data import SplitIndex
from motionid.metrics import equal_error_rate, verify_from_trials
from motionid.posture import PostureModel, assemble, clip_features, cov_basis, embed_rows, fit_config, matrix_trials

SEGMENT_WINDOWS = 20  # ~31.5 s at stride 1.5 s


def condition_of(stem: str) -> int:
    """BEAT2 stem {id}_{name}_{type}_{a}_{b}: type 0 ~1-min segments, type 1 ~10-min recordings."""
    return int(stem.split("_")[2])


def _l2(x):
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


def _agg(v):
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "folds": v.tolist()}


def _folds(processed_dir, k, n_val, seed):
    from motionid.kfold import _load_all, speaker_kfold

    everything = _load_all(Path(processed_dir))
    return everything, speaker_kfold(everything.speaker_ids, k=k, n_val=n_val, seed=seed)


def _sub(index: SplitIndex, speakers) -> SplitIndex:
    keep = set(int(s) for s in speakers)
    return SplitIndex(clips=[c for c in index.clips if c.speaker_id in keep])


# --------------------------------------------------------------------------- export

def export_embeddings(*, processed_dir, kfold_dir, checkpoint: str = "best", k: int = 5, n_val: int = 3, seed: int = 0) -> None:
    import torch

    from motionid.ablate import apply_input_mode
    from motionid.e1 import _select_device
    from motionid.encoder import load_encoder_from_payload

    kfold_dir = Path(kfold_dir)
    device = _select_device()
    everything, folds = _folds(processed_dir, k, n_val, seed)

    def embed(model, index, mode, rng):
        clip_emb, win_emb, win_clip = [], [], []
        with torch.no_grad():
            for ci, c in enumerate(index.clips):
                parts = []
                for s in range(0, c.joints.shape[0], 128):
                    x = apply_input_mode(c.joints[s : s + 128], mode, rng)
                    parts.append(model(torch.as_tensor(np.ascontiguousarray(x), device=device)).cpu().numpy())
                w = np.concatenate(parts)
                win_emb.append(w); win_clip.append(np.full(w.shape[0], ci))
                clip_emb.append(_l2(w.mean(0)))
        return np.stack(clip_emb), np.concatenate(win_emb).astype(np.float16), np.concatenate(win_clip)

    for i, fold in enumerate(folds):
        payload = torch.load(kfold_dir / f"fold{i}" / f"{checkpoint}.pt", map_location=device, weights_only=False)
        model = load_encoder_from_payload(payload).to(device).eval()
        mode = str(payload.get("input_mode", "full"))
        rng = np.random.default_rng(seed)
        out = {"epoch": np.int64(payload["epoch"]), "input_mode": np.array(mode)}
        for split in ("val", "test"):
            idx = _sub(everything, fold[split])
            ce, we, wc = embed(model, idx, mode, rng)
            out.update({f"{split}_emb": ce, f"{split}_spk": idx.speaker_ids, f"{split}_con": idx.content_ids,
                        f"{split}_stems": np.asarray([c.stem for c in idx.clips])})
            if split == "test":
                out.update({"test_win_emb": we, "test_win_clip": wc})
        np.savez_compressed(kfold_dir / f"fold{i}" / f"emb_{checkpoint}.npz", **out)
        print(f"{kfold_dir.name} fold {i}: exported ({checkpoint}, epoch {int(payload['epoch'])})", flush=True)


# --------------------------------------------------------------------------- fusion (val-weighted)

def _component(src: str, fold: int, split: str):
    """src = 'neural:<kfold_dir>[:ckpt]' or 'posture:<posture_dir>[:valsel|lda]' -> (score matrix, spk, con, stems)."""
    kind, path, *rest = src.split(":")
    if kind == "neural":
        d = np.load(Path(path) / f"fold{fold}" / f"emb_{rest[0] if rest else 'best'}.npz")
        e = d[f"{split}_emb"].astype(np.float64)
        return e @ e.T, d[f"{split}_spk"], d[f"{split}_con"], d[f"{split}_stems"]
    d = np.load(Path(path) / f"fold{fold}_valsel.npz")
    key = f"{split}_score" + ("_lda" if rest and rest[0] == "lda" else "")
    return d[key], d[f"{split}_spk"], d[f"{split}_con"], d[f"{split}_stems"]


def _z(scores):
    sd = scores.std()
    return (scores - scores.mean()) / (sd if sd > 1e-12 else 1.0)


def fusion_valsel(sources: list[str], *, k: int = 5, weights=np.linspace(0, 1, 11)) -> dict:
    """Two-component late fusion; weight on the second component chosen per fold on VAL trials."""
    assert len(sources) == 2
    rows = {"eer": [], "auc": [], "w": [], "comp0": [], "comp1": []}
    for i in range(k):
        trials = {}
        for split in ("val", "test"):
            comps = [_component(s, i, split) for s in sources]
            assert all(np.array_equal(comps[0][3], c[3]) for c in comps), "clip order mismatch between components"
            spk, con = comps[0][1], comps[0][2]
            per = [matrix_trials(c[0], spk, con) for c in comps]
            trials[split] = (per[0][0], [_z(p[1]) for p in per])
        best_w, best_v = 0.0, np.inf
        for w in weights:
            lab, (a, b) = trials["val"]
            v = verify_from_trials(lab, (1 - w) * a + w * b).eer
            if v < best_v - 1e-12:
                best_w, best_v = float(w), v
        lab, (a, b) = trials["test"]
        r = verify_from_trials(lab, (1 - best_w) * a + best_w * b)
        rows["eer"].append(r.eer); rows["auc"].append(r.auc); rows["w"].append(best_w)
        rows["comp0"].append(verify_from_trials(lab, a).eer); rows["comp1"].append(verify_from_trials(lab, b).eer)
    return {"sources": sources, "eer": _agg(rows["eer"]), "auc": _agg(rows["auc"]), "weights": rows["w"],
            "component_eer": [_agg(rows["comp0"]), _agg(rows["comp1"])],
            "rule": "weight on component 2 in {0,0.1,...,1} chosen per fold on val trials; scores z-normalised per split (label-free)"}


def run_fusions(*, pairs: list[list[str]], out: str | Path, k: int = 5) -> dict:
    res = {}
    for a, b in pairs:
        name = f"{a.split(':')[1].rstrip('/').split('/')[-1]}+{b.split(':')[1].rstrip('/').split('/')[-1]}"
        res[name] = fusion_valsel([a, b], k=k)
        r = res[name]
        print(f"{name:50s} EER {r['eer']['mean']:.3f} ± {r['eer']['std']:.3f}  w={r['weights']}  parts {r['component_eer'][0]['mean']:.3f}/{r['component_eer'][1]['mean']:.3f}", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- cross-condition (C)

def _segments(n_windows: int, rng, per_clip: int = 2, size: int = SEGMENT_WINDOWS):
    if n_windows < 5:
        return []
    if n_windows < size:
        return [np.arange(n_windows)]
    starts = np.arange(0, n_windows - size + 1, size)
    pick = rng.choice(len(starts), size=min(per_clip, len(starts)), replace=False)
    return [np.arange(starts[p], starts[p] + size) for p in sorted(pick)]


def _cond_eers(S, seg_spk, seg_clip, seg_cond):
    iu = np.triu_indices(len(seg_spk), k=1)
    i, j = iu
    diff_clip = seg_clip[i] != seg_clip[j]
    out = {}
    for name, m in (("same_cond0", (seg_cond[i] == 0) & (seg_cond[j] == 0)),
                    ("same_cond1", (seg_cond[i] == 1) & (seg_cond[j] == 1)),
                    ("cross", seg_cond[i] != seg_cond[j])):
        keep = diff_clip & m
        lab = (seg_spk[i][keep] == seg_spk[j][keep]).astype(np.int32)
        out[name] = float(verify_from_trials(lab, S[i[keep], j[keep]]).eer) if 0 < lab.sum() < len(lab) else float("nan")
    keep = diff_clip & (seg_cond[i] == seg_cond[j])
    lab = (seg_spk[i][keep] == seg_spk[j][keep]).astype(np.int32)
    out["same_cond"] = float(verify_from_trials(lab, S[i[keep], j[keep]]).eer)
    return out


def cross_condition(*, processed_dir, neural: dict[str, str], posture_dir: str | None, out, k: int = 5, n_val: int = 3,
                    seed: int = 0, cov_rank: int = 12) -> dict:
    """Same-condition vs cross-condition EER on fixed-length segments (2 per test clip, ~31.5 s each)."""
    everything, folds = _folds(processed_dir, k, n_val, seed)
    spk_all = everything.speaker_ids
    stems_all = np.asarray([c.stem for c in everything.clips])
    results: dict[str, dict[str, list]] = {}

    def add(method, eers):
        for t, v in eers.items():
            results.setdefault(method, {}).setdefault(t, []).append(v)

    for i, fold in enumerate(folds):
        rng = np.random.default_rng(seed + 100 + i)
        te = np.where(np.isin(spk_all, fold["test"]))[0]
        segs = []  # (clip row in everything, window indices)
        for r in te:
            for s in _segments(everything.clips[r].joints.shape[0], rng):
                segs.append((r, s))
        seg_clip = np.asarray([r for r, _ in segs])
        seg_spk = spk_all[seg_clip]
        seg_cond = np.asarray([condition_of(stems_all[r]) for r in seg_clip])
        # posture: LDA|ms baseline and the fold's val-selected config, both fitted on train speakers
        configs = {"lda_ms": "lda|ms"}
        if posture_dir:
            configs["posture_valsel"] = str(np.load(Path(posture_dir) / f"fold{i}_valsel.npz")["config"])
        need_cov = any("cov" in c for c in configs.values())
        basis = cov_basis(everything, fold["train"], r=cov_rank, seed=seed) if need_cov else None
        tr = np.where(np.isin(spk_all, fold["train"]))[0]
        feats_tr = clip_features(SplitIndex(clips=[everything.clips[r] for r in tr]), basis, max_windows=20, seed=seed + i)
        seg_index = SplitIndex(clips=[type(everything.clips[r])(joints=everything.clips[r].joints[s], speaker_id=everything.clips[r].speaker_id,
                                                                content_id=everything.clips[r].content_id, stem=everything.clips[r].stem, split="seg")
                                      for r, s in segs])
        feats_seg = clip_features(seg_index, basis, max_windows=None, seed=0)
        for name, cfg in configs.items():
            kind, fset = cfg.split("|")
            model = fit_config(feats_tr, fset, kind, np.arange(len(tr)), spk_all[tr])
            e = embed_rows(model, feats_seg, fset, np.arange(len(segs)))
            add(name, _cond_eers(model.score_matrix(e), seg_spk, seg_clip, seg_cond))
        for name, kdir in neural.items():
            d = np.load(Path(kdir) / f"fold{i}" / "emb_best.npz")
            stems = d["test_stems"]
            assert np.array_equal(stems, stems_all[te])
            we, wc = d["test_win_emb"].astype(np.float64), d["test_win_clip"]
            pos = {r: j for j, r in enumerate(te)}
            e = np.stack([_l2(we[wc == pos[r]][s].mean(0)) for r, s in segs])
            add(name, _cond_eers(e @ e.T, seg_spk, seg_clip, seg_cond))
        n0, n1 = int((seg_cond == 0).sum()), int((seg_cond == 1).sum())
        print(f"fold {i}: segments cond0={n0} cond1={n1} | " + " ".join(f"{m}: same {v['same_cond'][-1]:.3f} cross {v['cross'][-1]:.3f}" for m, v in results.items()), flush=True)
    summary = {"segment_windows": SEGMENT_WINDOWS, "segments_per_clip": 2, "seed": seed,
               "conditions": {"0": "~1-min segments (1464 clips)", "1": "~10-min recordings (156 clips)"},
               "results": {m: {t: _agg(v) for t, v in r.items()} for m, r in results.items()}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(summary, indent=2))
    for m, r in summary["results"].items():
        print(f"{m:16s} " + "  ".join(f"{t} {r[t]['mean']:.3f}±{r[t]['std']:.3f}" for t in ("same_cond", "same_cond0", "same_cond1", "cross")))
    return summary


# --------------------------------------------------------------------------- paired comparison (D)

def _eer_subset(S, spk, con, keep_spk):
    m = np.isin(spk, keep_spk)
    lab, sc = matrix_trials(S[np.ix_(m, m)], spk[m], con[m])
    if lab.min() == lab.max():
        return np.nan
    return equal_error_rate(lab, sc)[0]


def paired(*, a: list[str], b: list[str], n_boot: int = 1000, seed: int = 0, k: int = 5) -> dict:
    """a/b: lists of component sources, one per fold seed (same format as fusion). Diff = EER(a) - EER(b)."""
    rng = np.random.default_rng(seed)
    per_fold = []
    mats = []
    for sa, sb in zip(a, b):
        for i in range(k):
            Sa, spk, con, st = _component(sa, i, "test")
            Sb, spkb, conb, stb = _component(sb, i, "test")
            assert np.array_equal(st, stb)
            ea, eb = _eer_subset(Sa, spk, con, np.unique(spk)), _eer_subset(Sb, spk, con, np.unique(spk))
            per_fold.append({"fold_seed_src": sa, "fold": i, "eer_a": float(ea), "eer_b": float(eb), "diff": float(ea - eb)})
            mats.append((Sa, Sb, spk, con))
    d = np.asarray([r["diff"] for r in per_fold])
    nz = d[np.abs(d) > 1e-12]
    n_neg = int((nz < 0).sum())
    n = len(nz)
    p_sign = min(1.0, 2 * sum(comb(n, x) for x in range(0, min(n_neg, n - n_neg) + 1)) / 2 ** n) if n else 1.0
    boots = []
    for _ in range(n_boot):
        diffs = []
        for Sa, Sb, spk, con in mats:
            keep = np.unique(rng.choice(np.unique(spk), size=len(np.unique(spk)), replace=True))
            if keep.size < 2:
                continue
            ea, eb = _eer_subset(Sa, spk, con, keep), _eer_subset(Sb, spk, con, keep)
            if np.isfinite(ea) and np.isfinite(eb):
                diffs.append(ea - eb)
        boots.append(np.mean(diffs))
    boots = np.asarray(boots)
    return {"n_folds": len(d), "mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)),
            "eer_a": _agg([r["eer_a"] for r in per_fold]), "eer_b": _agg([r["eer_b"] for r in per_fold]),
            "a_better_folds": n_neg, "b_better_folds": int((nz > 0).sum()), "ties": int(len(d) - n),
            "sign_test_p_two_sided": float(p_sign),
            "speaker_bootstrap": {"n": n_boot, "mean": float(boots.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                  "p_a_not_better": float(np.mean(boots >= 0))},
            "per_fold": per_fold}



# --------------------------------------------------------------------------- 2x2 enrol/test conditions (C follow-up)

def _segment_scorers(everything, fold, i, *, neural, posture_dir, seed, cov_rank):
    """Segments of the fold's test clips and, per method, a function scoring (templates, probes)."""
    spk_all = everything.speaker_ids
    stems_all = np.asarray([c.stem for c in everything.clips])
    rng = np.random.default_rng(seed + 100 + i)
    te = np.where(np.isin(spk_all, fold["test"]))[0]
    segs = [(r, s) for r in te for s in _segments(everything.clips[r].joints.shape[0], rng)]
    seg_clip = np.asarray([r for r, _ in segs])
    info = {"spk": spk_all[seg_clip], "clip": seg_clip, "cond": np.asarray([condition_of(stems_all[r]) for r in seg_clip])}
    methods = {}
    configs = {"lda_ms": "lda|ms"}
    if posture_dir:
        configs["posture_valsel"] = str(np.load(Path(posture_dir) / f"fold{i}_valsel.npz")["config"])
    basis = cov_basis(everything, fold["train"], r=cov_rank, seed=seed) if any("cov" in c for c in configs.values()) else None
    tr = np.where(np.isin(spk_all, fold["train"]))[0]
    feats_tr = clip_features(SplitIndex(clips=[everything.clips[r] for r in tr]), basis, max_windows=20, seed=seed + i)
    proto = everything.clips[0]
    seg_index = SplitIndex(clips=[type(proto)(joints=everything.clips[r].joints[w], speaker_id=everything.clips[r].speaker_id,
                                              content_id=everything.clips[r].content_id, stem=everything.clips[r].stem, split="seg")
                                  for r, w in segs])
    feats_seg = clip_features(seg_index, basis, max_windows=None, seed=0)
    for name, cfg in configs.items():
        kind, fset = cfg.split("|")
        model = fit_config(feats_tr, fset, kind, np.arange(len(tr)), spk_all[tr])
        e = embed_rows(model, feats_seg, fset, np.arange(len(segs)))
        methods[name] = (e, lambda T, P, m=model: m.score_matrix(np.vstack([T, P]))[: len(T), len(T):])
    for name, kdir in neural.items():
        d = np.load(Path(kdir) / f"fold{i}" / "emb_best.npz")
        assert np.array_equal(d["test_stems"], stems_all[te])
        we, wc = d["test_win_emb"].astype(np.float64), d["test_win_clip"]
        pos = {r: j for j, r in enumerate(te)}
        e = np.stack([_l2(we[wc == pos[r]][w].mean(0)) for r, w in segs])
        methods[name] = (e, lambda T, P: _l2(T) @ _l2(P).T)
    return info, methods


def enrol_test_eer(emb, scorer, info, enrol_cond: int, test_cond: int, *, n_enrol: int = 10, reps: int = 20, seed: int = 0) -> float:
    """Template = mean of n_enrol segments (distinct clips) of enrol_cond per speaker; probes = all test_cond segments."""
    rng = np.random.default_rng(seed)
    spk, clip, cond = info["spk"], info["clip"], info["cond"]
    probes = np.where(cond == test_cond)[0]
    eers = []
    for _ in range(reps):
        labels, scores = [], []
        for s in np.unique(spk):
            cand = np.where((spk == s) & (cond == enrol_cond))[0]
            clips = np.unique(clip[cand])
            if len(clips) < 2:
                continue
            chosen = rng.choice(clips, size=min(n_enrol, len(clips) - 1 if enrol_cond == test_cond else len(clips)), replace=False)
            idx = [rng.choice(cand[clip[cand] == c]) for c in chosen]
            T = emb[idx].mean(0, keepdims=True)
            ok = ~np.isin(clip[probes], chosen)  # never probe with a segment from an enrolment clip
            P = probes[ok]
            sc = scorer(T, emb[P])[0]
            labels.append((spk[P] == s).astype(np.int32)); scores.append(sc)
        lab, sc = np.concatenate(labels), np.concatenate(scores)
        eers.append(equal_error_rate(lab, sc)[0])
    return float(np.mean(eers))


def cross_condition_2x2(*, processed_dir, neural: dict[str, str], posture_dir: str | None, out, k: int = 5, n_val: int = 3,
                        seed: int = 0, cov_rank: int = 12, n_enrol: int = 10, reps: int = 20) -> dict:
    everything, folds = _folds(processed_dir, k, n_val, seed)
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    res: dict[str, dict[str, list]] = {}
    for i, fold in enumerate(folds):
        info, methods = _segment_scorers(everything, fold, i, neural=neural, posture_dir=posture_dir, seed=seed, cov_rank=cov_rank)
        for name, (emb, scorer) in methods.items():
            for e_c, t_c in cells:
                key = f"enrol{e_c}_test{t_c}"
                res.setdefault(name, {}).setdefault(key, []).append(
                    enrol_test_eer(emb, scorer, info, e_c, t_c, n_enrol=n_enrol, reps=reps, seed=seed + i))
        print(f"fold {i}: " + " | ".join(f"{m} " + " ".join(f"{c}={v[c][-1]:.3f}" for c in v) for m, v in res.items()), flush=True)
    summary = {"protocol": f"template = mean of {n_enrol} segments from distinct clips of the enrol condition; probes = all "
                           f"segments of the test condition (never from an enrolment clip); EER averaged over {reps} draws per fold",
               "segment_windows": SEGMENT_WINDOWS, "conditions": {"0": "~1-min clips", "1": "~10-min recordings"},
               "results": {}}
    for m, r in res.items():
        cellres = {c: _agg(v) for c, v in r.items()}
        mism = {f"test{t}": _agg(np.asarray(r[f"enrol{1 - t}_test{t}"]) - np.asarray(r[f"enrol{t}_test{t}"])) for t in (0, 1)}
        summary["results"][m] = {"cells": cellres, "mismatch_effect_cross_minus_same": mism}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(summary, indent=2))
    for m, r in summary["results"].items():
        c = r["cells"]; mm = r["mismatch_effect_cross_minus_same"]
        print(f"{m:16s} " + " ".join(f"{k_} {v['mean']:.3f}±{v['std']:.3f}" for k_, v in c.items())
              + f" | mismatch test0 {mm['test0']['mean']:+.3f} test1 {mm['test1']['mean']:+.3f}")
    return summary
