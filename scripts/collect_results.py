"""Collect every official MotionID result into results/per_fold.csv + results/summary.json.

Usage: python scripts/collect_results.py [--runs DIR] [--processed DIR] [--out results]
Missing runs are skipped (listed under "missing").
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

RUNS = Path("/mnt/disk1/vaishnavi/motionid/runs")
ARCHIVE = Path("/mnt/disk1/vaishnavi/motionid/runs_archive")
PROCESSED = Path("/mnt/disk1/vaishnavi/motionid/processed")


def agg(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n_folds": int(len(a))}


class Collector:
    def __init__(self):
        self.rows: list[dict] = []
        self.summary: dict = {"kfold": {}, "single_split": {}, "missing": []}

    def load(self, path: Path):
        if not path.exists():
            self.summary["missing"].append(str(path))
            return None
        return json.loads(path.read_text())

    def add_folds(self, group: str, method: str, metric: str, folds: list[float], source: Path, test_speakers=None):
        for i, v in enumerate(folds):
            self.rows.append({"group": group, "method": method, "metric": metric, "fold": i, "value": float(v),
                              "test_speakers": " ".join(map(str, test_speakers[i])) if test_speakers else "",
                              "source": str(source)})
        self.summary["kfold"].setdefault(group, {}).setdefault(method, {})[metric] = {**agg(folds), "source": str(source)}

    def kfold_run(self, group: str, run: Path, methods=("e1",), label=None):
        s = self.load(run / "summary.json")
        if s is None:
            return
        if "mean_std" not in s:  # kfold rewrites summary.json after every fold; no mean_std = run did not finish
            self.summary["missing"].append(f"{run / 'summary.json'} (incomplete: {len(s['folds'])} of 5 folds)")
            return
        spk = [f["test"] for f in s["folds"]]
        for m in methods:
            if m not in s["folds"][0]["results"]:
                continue
            name = label if (label and m == "e1") else m
            for metric in ("eer", "auc"):
                self.add_folds(group, name, metric, [f["results"][m][metric] for f in s["folds"]], run / "summary.json", spk)
        if "e1_last_epoch" in s and "e1" in methods and s.get("checkpoint") != "last":
            # older runs evaluated best.pt; their last-epoch test EER lives in the training history
            self.add_folds(group, (label or "e1") + "@last_epoch", "eer", s["e1_last_epoch"]["test_eer"], run / "summary.json", spk)

    def stats_run(self, group: str, run: Path):
        s = self.load(run / "summary.json")
        if s is None:
            return
        spk = [f["test"] for f in s["folds"]]
        for m in s["folds"][0]["results"]:
            for metric in ("eer", "auc"):
                self.add_folds(group, m, metric, [f["results"][m][metric] for f in s["folds"]], run / "summary.json", spk)

    def posture_run(self, group: str, run: Path):
        s = self.load(run / "summary.json")
        if s is None:
            return
        for m, r in s["results"].items():
            for metric in ("eer", "auc"):
                self.add_folds(group, m, metric, r[metric]["folds"], run / "summary.json")

    def e4_run(self, group: str, method: str, summary_path: Path):
        s = self.load(summary_path)
        if s is None:
            return
        spk = [f["test"] for f in s["folds"]]
        for key in ("real_real", "gen_gen", "real_gen"):
            for metric in ("eer", "auc"):
                self.add_folds(group, f"{method}:{key}", metric, [f[key][metric] for f in s["folds"]], summary_path, spk)
        self.add_folds(group, f"{method}:domain", "auc", [f["domain_auc"] for f in s["folds"]], summary_path, spk)

    def reeval(self, group: str, method: str, path: Path):
        d = self.load(path)
        if d is None:
            return
        spk = [f["test"] for f in d["folds"]]
        for metric in ("eer", "auc"):
            self.add_folds(group, method, metric, [f[metric] for f in d["folds"]], path, spk)

    def seed_average(self, group: str, method: str, runs: list[Path]):
        """Per-fold mean over training seeds (same folds), then mean +- std over folds; plus seed spread."""
        per = []
        for r in runs:
            s = self.load(r / "summary.json")
            if s is None:
                return
            per.append([f["results"]["e1"]["eer"] for f in s["folds"]])
        per = np.asarray(per)  # (n_seeds, n_folds)
        self.add_folds(group, method, "eer", per.mean(0).tolist(), runs[0] / "summary.json")
        self.summary["kfold"][group][method]["eer"]["n_seeds"] = int(per.shape[0])
        self.summary["kfold"][group][method]["eer"]["seed_means"] = per.mean(1).tolist()
        self.summary["kfold"][group][method]["eer"]["sources"] = [str(r / "summary.json") for r in runs]

    def posture_summary(self, group: str, path: Path, label: str = ""):
        d = self.load(path)
        if d is None:
            return
        self.add_folds(group, f"{label}posture_valsel", "eer", d["valsel"]["eer"]["folds"], path)
        self.summary["kfold"][group][f"{label}posture_valsel"]["eer"]["configs"] = d["valsel"]["configs"]
        for cfg, r in d["configs"].items():
            self.add_folds(group, f"{label}cfg:{cfg}", "eer", r["test_eer"]["folds"], path)
            self.add_folds(group, f"{label}cfg:{cfg}", "val_eer", r["val_eer"]["folds"], path)

    def fusion_file(self, group: str, path: Path):
        d = self.load(path)
        if d is None:
            return
        for name, r in d.items():
            self.add_folds(group, name, "eer", r["eer"]["folds"], path)
            self.summary["kfold"][group][name]["eer"]["weights"] = r["weights"]
            self.summary["kfold"][group][name]["eer"]["component_eer_means"] = [x["mean"] for x in r["component_eer"]]

    def cross_file(self, group: str, path: Path):
        d = self.load(path)
        if d is None:
            return
        for m, r in d["results"].items():
            for t, v in r.items():
                self.add_folds(group, m, f"eer_{t}", v["folds"], path)

    def pooled(self, group: str, method: str, parts: list[tuple[Path, str]]):
        """Concatenate per-fold EERs from several fold seeds (15 folds); parts = (file, kind)."""
        vals = []
        for path, kind in parts:
            d = self.load(path)
            if d is None:
                return
            if kind == "reeval":
                vals += [f["eer"] for f in d["folds"]]
            elif kind.startswith("posture:"):
                key = kind.split(":", 1)[1]
                vals += d["valsel"]["eer"]["folds"] if key == "valsel" else d["configs"][key]["test_eer"]["folds"]
        self.add_folds(group, method, "eer", vals, parts[0][0])
        self.summary["kfold"][group][method]["eer"]["sources"] = [str(p) for p, _ in parts]

    def single(self, name: str, path: Path, pick=lambda d: d):
        d = self.load(path)
        if d is not None:
            self.summary["single_split"][name] = {"value": pick(d), "source": str(path)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--archive", default=str(ARCHIVE))
    ap.add_argument("--processed", default=str(PROCESSED))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    runs, arch, proc, out = Path(a.runs), Path(a.archive), Path(a.processed), Path(a.out)
    c = Collector()

    # official (mean-body FK, last-epoch checkpoints)
    c.kfold_run("official", runs / "kfold", methods=("e1", "emage", "pose6d_mean"), label="e1_full")
    for mode in ("static", "centered", "velocity", "shuffle"):
        c.kfold_run("official", runs / f"kfold_{mode}", label=f"e1_{mode}")
    c.stats_run("official", runs / "kfold_stats")
    c.posture_run("posture_analysis", runs / "posture_analysis")
    c.e4_run("e4_kfold", "e1", runs / "e4_kfold_e1" / "summary.json")
    c.e4_run("e4_kfold", "grl_lambda1.0", runs / "grl_kfold_l1" / "e4" / "summary.json")
    c.e4_run("e4_kfold", "grl_lambda0.3", runs / "grl_kfold_l03" / "e4" / "summary.json")
    c.e4_run("e4_kfold", "grl_v2_lambda1.0", runs / "grl_v2_l1" / "e4" / "summary.json")
    c.e4_run("e4_kfold", "grl_v2_lambda3.0", runs / "grl_v2_l3" / "e4" / "summary.json")
    # seed replicates (same folds, different training seed) and val-selected checkpoints
    for sd in (1, 2):
        c.kfold_run("official_seeds", runs / f"kfold_seed{sd}", label=f"e1_full_seed{sd}")
    c.seed_average("official_seeds", "e1_full_mean_of_3_seeds", [runs / "kfold", runs / "kfold_seed1", runs / "kfold_seed2"])
    best = [c.load(runs / r / "reeval_best.json") for r in ("kfold", "kfold_seed1", "kfold_seed2")]
    if all(best):
        per = np.asarray([[f["eer"] for f in b["folds"]] for b in best])
        c.add_folds("official_seeds", "e1_full_val_selected_mean_of_3_seeds", "eer", per.mean(0).tolist(),
                    runs / "kfold" / "reeval_best.json", [f["test"] for f in best[0]["folds"]])
        c.summary["kfold"]["official_seeds"]["e1_full_val_selected_mean_of_3_seeds"]["eer"]["seed_means"] = per.mean(1).tolist()
        c.summary["headline"] = {"e1_5fold_eer": c.summary["kfold"]["official_seeds"]["e1_full_val_selected_mean_of_3_seeds"]["eer"],
                                 "rule": "per-fold checkpoint with lowest val EER (val speakers only), mean over 3 training seeds"}
    for name in ("kfold", "kfold_static", "kfold_centered", "kfold_velocity", "kfold_shuffle", "kfold_seed1", "kfold_seed2"):
        c.reeval("official_best_ckpt_val_selected", name.replace("kfold", "e1_full") if name == "kfold" else "e1_" + name.replace("kfold_", ""),
                 runs / name / "reeval_best.json")
    c.reeval("earlier_mean_body_run", "e1_full@best", arch / "b0_kfold" / "reeval_best.json")
    c.reeval("earlier_mean_body_run", "e1_full@last", arch / "b0_kfold" / "reeval_last.json")

    # ablation: person-betas FK (shape leak through bone directions); best.pt + last-epoch history
    c.kfold_run("ablation_person_betas", arch / "kfold", label="e1_full")
    c.kfold_run("ablation_person_betas", arch / "kfold_static", label="e1_static")
    c.kfold_run("ablation_person_betas", arch / "kfold_shuffle", label="e1_shuffle")
    c.stats_run("ablation_person_betas", arch / "kfold_stats")

    # single split / non-fold results
    c.single("probe_mean_body", proc / "probe_beat2.json",
             lambda d: {k: {"accuracy": d[k]["accuracy"], "chance": d[k]["chance"]} for k in ("before", "after_retarget", "pipeline", "rest_shape")} | {"pass": d["pass"]})
    c.single("probe_person_betas", proc / "probe_beat2_person_betas.json",
             lambda d: {k: {"accuracy": d[k]["accuracy"], "chance": d[k]["chance"]} for k in ("before", "after_retarget", "pipeline", "rest_shape")} | {"pass": d["pass"]})
    for split in ("val", "test"):
        c.single(f"e1_{split}", runs / "e1" / f"{split}.json",
                 lambda d: {k: d[k] for k in ("auc", "eer", "eer_mean", "eer_std", "eer_ci95", "n_positive", "n_negative")})
    c.single("e2_test", runs / "e2" / "summary.json",
             lambda d: {m: {k: v[k] for k in ("auc", "eer", "eer_mean", "eer_std")} for m, v in d["splits"]["test"].items()})
    c.single("e3_rank1", runs / "e3" / "summary.json", lambda d: d["methods"])
    c.single("e4_single_split_default_id", runs / "e4_default_id" / "summary.json",
             lambda d: {"real_real": {k: d["real_real"][k] for k in ("auc", "eer")}, "gen_gen": {k: d["gen_gen"][k] for k in ("auc", "eer")},
                        "real_gen": {k: d["real_gen"][k] for k in ("auc", "eer")}, "domain_auc": d["domain_probe"]["auc_grouped_cv"]})
    c.single("e4_whose_identity", runs / "e4_whose_identity" / "summary.json")
    c.single("e4_whose_identity_scott_unseen", runs / "e4_whose_identity_scott_unseen" / "summary.json")

    # ------------------------------------------------------------------ round 2
    h55, ho = Path(str(proc) + "_hands55"), Path(str(proc) + "_handsonly")
    probe_pick = lambda d: {k: {"accuracy": d[k]["accuracy"], "chance": d[k]["chance"]} for k in ("before", "after_retarget", "pipeline", "rest_shape")} | {"pass": d["pass"]}
    c.single("r2_probe_hands55_all_bones", h55 / "probe_all.json", probe_pick)
    c.single("r2_probe_hands55_finger_bones", h55 / "probe_hands.json", probe_pick)
    c.stats_run("r2_hands_body+hands", runs / "r2_stats_hands55")
    c.stats_run("r2_hands_only", runs / "r2_stats_handsonly")
    c.kfold_run("r2_hands_body+hands", runs / "r2_kfold_hands55", label="e1_full")
    c.reeval("r2_hands_body+hands", "e1_full@best", runs / "r2_kfold_hands55" / "reeval_best.json")
    for mode in ("", "_static", "_centered", "_velocity"):
        name = "e1_" + (mode.lstrip("_") or "full")
        c.kfold_run("r2_hands_only", runs / f"r2_kfold_handsonly{mode}", label=name)
        c.reeval("r2_hands_only", name + "@best", runs / f"r2_kfold_handsonly{mode}" / "reeval_best.json")
    for sd in (0, 1, 2):
        c.posture_summary(f"r2_posture_foldseed{sd}", runs / f"r2_posture_seed{sd}" / "summary.json")
    for arch, run in (("pdnet", "r2_kfold_pdnet"), ("stats_net", "r2_kfold_stats_net")):
        c.kfold_run("r2_neural", runs / run, label=arch)
        c.reeval("r2_neural", arch + "@best", runs / run / "reeval_best.json")
    c.fusion_file("r2_fusion_best_ckpt", runs / "r2_fusion" / "round1_models.json")
    c.fusion_file("r2_fusion_last_ckpt", runs / "r2_fusion" / "last_ckpt_models.json")
    c.cross_file("r2_cross_condition", runs / "r2_cross_condition" / "summary.json")
    for sd in (1, 2):
        c.kfold_run("r2_foldseeds", runs / f"r2_kfold_e1_foldseed{sd}", label=f"e1_full_foldseed{sd}")
    # fold seed 1 E1 has not been run: pool the fold seeds that exist, with a matched LDA pool
    c.pooled("r2_foldseeds", "e1_full@best_foldseeds0+2", [(runs / "kfold" / "reeval_best.json", "reeval"),
             (runs / "r2_kfold_e1_foldseed2" / "reeval_best.json", "reeval")])
    c.pooled("r2_foldseeds", "lda_ms_foldseeds0+2", [(runs / f"r2_posture_seed{sd}" / "summary.json", "posture:lda|ms") for sd in (0, 2)])
    c.pooled("r2_foldseeds", "lda_ms_3foldseeds", [(runs / f"r2_posture_seed{sd}" / "summary.json", "posture:lda|ms") for sd in (0, 1, 2)])
    c.pooled("r2_foldseeds", "posture_valsel_3foldseeds", [(runs / f"r2_posture_seed{sd}" / "summary.json", "posture:valsel") for sd in (0, 1, 2)])
    c.single("r2_cross_condition_2x2", runs / "r2_cross_condition" / "enrol_2x2.json", lambda d: d["results"])
    c.summary["incomplete"] = {
        "incomplete_or_missing": [
            "r2_kfold_handsonly_velocity: 1 of 5 folds trained (no result)",
            "r2_kfold_e1_foldseed1: never ran (E1 repeated 5-fold has fold seeds 0 and 2 only)",
            "best.pt (val-selected) re-scores for all hands runs: missing (last-epoch numbers are complete)",
            "r2_kfold_pdnet best.pt export: 2 of 5 folds (pdnet reported at last epoch; no fusion/cross-condition/bootstrap for pdnet)",
            "r2_fusion/last_ckpt_models.json (fusion weights from last-epoch val scores): not run",
        ]}
    for f in sorted((runs / "r2_paired").glob("*.json")) if (runs / "r2_paired").exists() else []:
        c.single(f"r2_paired_{f.stem}", f, lambda d: {k: v for k, v in d.items() if k != "per_fold"})

    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_fold.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "method", "metric", "fold", "value", "test_speakers", "source"])
        w.writeheader()
        w.writerows(c.rows)
    (out / "summary.json").write_text(json.dumps(c.summary, indent=2))
    print(f"wrote {out}/per_fold.csv ({len(c.rows)} rows) and {out}/summary.json; missing={len(c.summary['missing'])}")
    for p in c.summary["missing"]:
        print("  missing:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
