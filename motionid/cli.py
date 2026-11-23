"""CLI: synthesize a morphology-leak check, or canonicalize pose files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from motionid.beat2 import (
    DEFAULT_BEAT2_ROOT,
    DEFAULT_PROCESSED,
    morphology_probe_beat2,
    prepare_beat2,
)
from motionid.e1 import DEFAULT_RUNS, eval_e1, train_e1
from motionid.e2 import DEFAULT_EMAGE_ROOT, run_e2
from motionid.e3 import run_e3
from motionid.augment import AugmentConfig
from motionid.ablate import INPUT_MODES, run_stats_kfold
from motionid.analysis import run_posture_analysis
from motionid.kfold import run_kfold
from motionid.e4 import DEFAULT_GEN_DIR, run_e4
from motionid.canonicalize import CanonicalizeConfig, canonicalize
from motionid.io import load_joint_sequence, load_windows, save_windows
from motionid.pipeline import PipelineConfig, process_clips
from motionid.probe import ProbeResult, run_bone_length_probe
from motionid.smplx_fk import DEFAULT_SMPLX_NEUTRAL
from motionid.synth import synthesize_dataset
from motionid.windows import WindowConfig


def _print_probe(label: str, result: ProbeResult) -> None:
    auc = f"{result.auc_ovr:.3f}" if result.auc_ovr is not None else "n/a"
    print(
        f"{label}: accuracy={result.accuracy:.3f} chance={result.chance:.3f} "
        f"auc_ovr={auc} n={result.n_samples} ids={result.n_identities}"
    )


def cmd_synth_probe(args: argparse.Namespace) -> int:
    raw = synthesize_dataset(
        n_identities=args.identities,
        n_contents=args.contents,
        frames=args.frames,
        seed=args.seed,
    )
    before = run_bone_length_probe(raw["joints"], raw["speaker_ids"], seed=args.seed)
    config = PipelineConfig(
        canonicalize=CanonicalizeConfig(n_joints=raw["joints"].shape[-2]),
        windows=WindowConfig(window_frames=min(90, args.frames), stride=45),
    )
    joints_c, speakers, contents = process_clips(
        raw["joints"], raw["speaker_ids"], raw["content_ids"], config
    )
    after = run_bone_length_probe(joints_c, speakers, seed=args.seed)
    if args.out:
        save_windows(
            args.out,
            joints_c,
            speakers,
            contents,
            fps=float(raw["fps"]),
            extra={"split": np.array("synthetic")},
        )
        print(f"wrote {args.out} shape={joints_c.shape}")
    _print_probe("before canonicalization", before)
    _print_probe("after  canonicalization", after)
    ok_before = before.passes_morphology_present()
    ok_after = after.passes_morphology_removed()
    print(f"morphology recoverable before: {ok_before}")
    print(f"morphology stripped after:     {ok_after}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "before": before.__dict__,
                    "after": after.__dict__,
                    "pass": ok_before and ok_after,
                },
                indent=2,
            )
        )
    return 0 if (ok_before and ok_after) else 1


def cmd_canonicalize_file(args: argparse.Namespace) -> int:
    joints = load_joint_sequence(args.input)
    posed = canonicalize(joints, CanonicalizeConfig(n_joints=joints.shape[1]))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, posed.astype(np.float32))
    print(f"wrote {out} shape={posed.shape}")
    return 0


def cmd_probe_npz(args: argparse.Namespace) -> int:
    data = load_windows(args.input)
    result = run_bone_length_probe(data["joints"], data["speaker_ids"], seed=args.seed)
    _print_probe(str(args.input), result)
    return 0


def cmd_prepare_beat2(args: argparse.Namespace) -> int:
    max_clips = args.max_clips if args.max_clips > 0 else None
    manifest = prepare_beat2(
        beat2_root=args.beat2,
        out_dir=args.out,
        smplx_path=args.smplx,
        n_joints=args.n_joints,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
        max_clips=max_clips,
        zero_betas=not args.person_betas,
        hands_only=args.hands_only,
        min_energy=args.min_energy,
    )
    n_windows = sum(int(c["n_windows"]) for c in manifest["clips"])
    print(f"wrote {args.out} clips={len(manifest['clips'])} windows={n_windows}")
    print("splits", json.dumps(manifest["splits"]))
    return 0


def cmd_beat2_probe(args: argparse.Namespace) -> int:
    res = morphology_probe_beat2(
        beat2_root=args.beat2,
        smplx_path=args.smplx,
        n_joints=args.n_joints,
        clips_per_speaker=args.clips_per_speaker,
        max_windows_per_clip=args.max_windows_per_clip,
        seed=args.seed,
        zero_betas=not args.person_betas,
        bones=args.bones,
    )
    labels = {
        "before": "before canonicalization (person bones)",
        "after_retarget": "after  canonicalization (person betas)",
        "pipeline": "pipeline output (bone lengths)",
        "rest_shape": "pipeline rest pose (bone directions)",
    }
    for k, r in res.items():
        _print_probe(labels[k], r)
    ok = {
        "before": res["before"].passes_morphology_present(),
        "after_retarget": res["after_retarget"].passes_morphology_removed(),
        "pipeline": res["pipeline"].passes_morphology_removed(),
        "rest_shape": res["rest_shape"].passes_morphology_removed(),
    }
    for k, v in ok.items():
        print(f"{k:15s} pass={v}")
    passed = all(ok.values())
    print(f"morphology probe pass: {passed}")
    if args.json:
        Path(args.json).write_text(json.dumps({**{k: r.__dict__ for k, r in res.items()}, "checks": ok, "pass": passed}, indent=2))
    return 0 if passed else 1

def cmd_train_e1(args: argparse.Namespace) -> int:
    result = train_e1(
        processed_dir=args.processed,
        out_dir=args.out,
        embed_dim=args.embed_dim,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        n_speakers=args.n_speakers,
        lr=args.lr,
        temperature=args.temperature,
        seed=args.seed,
        bootstrap=args.bootstrap,
    )
    print(json.dumps({k: result[k] for k in ("best_eer", "out_dir", "device")}, indent=2))
    return 0


def cmd_eval_e1(args: argparse.Namespace) -> int:
    result = eval_e1(
        ckpt=args.ckpt,
        processed_dir=args.processed,
        split=args.split,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    payload = result.as_dict()
    print(
        f"{args.split}: auc={result.auc:.4f} eer={result.eer:.4f} "
        f"boot={result.eer_mean:.4f}±{result.eer_std:.4f} "
        f"pos={result.n_positive} neg={result.n_negative}"
    )
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2))
    return 0


def cmd_kfold(args: argparse.Namespace) -> int:
    run_kfold(
        processed_dir=args.processed,
        out_dir=args.out,
        k=args.k,
        n_val=args.n_val,
        seed=args.seed,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        skip_baselines=args.skip_baselines,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        augment=AugmentConfig(noise_std=args.noise, speed_min=args.speed_min, mirror=args.mirror),
        input_mode=args.input_mode,
        checkpoint=args.checkpoint,
        train_seed=args.train_seed,
        arch=args.arch,
    )
    return 0


def cmd_kfold_stats(args: argparse.Namespace) -> int:
    run_stats_kfold(
        processed_dir=args.processed,
        out_dir=args.out,
        k=args.k,
        n_val=args.n_val,
        seed=args.seed,
        bootstrap=args.bootstrap,
    )
    return 0


def cmd_eval_e2(args: argparse.Namespace) -> int:
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    summary = run_e2(
        processed_dir=args.processed,
        out_dir=args.out,
        emage_root=args.emage_root,
        splits=splits,
        methods=methods,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    print(json.dumps({"skipped_models": summary["skipped_models"], "out_dir": args.out}, indent=2))
    return 0


def cmd_eval_e3(args: argparse.Namespace) -> int:
    summary = run_e3(
        processed_dir=args.processed,
        e1_ckpt=args.e1_ckpt,
        e2_dir=args.e2_dir,
        out_dir=args.out,
        n_trials=args.trials,
        n_enrol=args.enrol,
        seed=args.seed,
    )
    print(json.dumps({"out_dir": args.out, "methods": list(summary["methods"].keys())}, indent=2))
    return 0


def cmd_eval_e4(args: argparse.Namespace) -> int:
    summary = run_e4(
        processed_dir=args.processed,
        gen_dir=args.gen_dir,
        e1_ckpt=args.e1_ckpt,
        out_dir=args.out,
        split=args.split,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    print(json.dumps({"out_dir": args.out, "domain": summary["domain_probe"]}, indent=2))
    return 0



def cmd_posture_analysis(args: argparse.Namespace) -> int:
    run_posture_analysis(processed_dir=args.processed, runs_dir=args.runs, out_dir=args.out,
                         k=args.k, n_val=args.n_val, seed=args.seed)
    return 0


def cmd_e4_kfold(args: argparse.Namespace) -> int:
    from motionid.grl import e4_kfold

    e4_kfold(processed_dir=args.processed, gen_dir=args.gen_dir, kfold_dir=args.kfold_dir, out_dir=args.out,
             k=args.k, n_val=args.n_val, seed=args.seed)
    return 0


def cmd_grl_kfold(args: argparse.Namespace) -> int:
    from motionid.grl import run_grl_kfold

    run_grl_kfold(processed_dir=args.processed, gen_dir=args.gen_dir, out_dir=args.out, k=args.k, n_val=args.n_val,
                  seed=args.seed, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                  lambda_max=args.lambda_max, domain_batch=args.domain_batch, clip_windows=args.clip_windows,
                  head_hidden=args.head_hidden, head_lr_mult=args.head_lr_mult)
    return 0


def cmd_e4_whose(args: argparse.Namespace) -> int:
    from motionid.grl import whose_identity

    whose_identity(processed_dir=args.processed, gen_dir=args.gen_dir, ckpt=args.ckpt, out_dir=args.out,
                   generator_speaker=args.generator_speaker)
    return 0


def cmd_kfold_reeval(args: argparse.Namespace) -> int:
    from motionid.analysis import reeval_kfold

    for d in args.kfold_dirs:
        reeval_kfold(processed_dir=args.processed, kfold_dir=d, checkpoint=args.checkpoint, k=args.k, n_val=args.n_val, seed=args.seed)
    return 0


def cmd_posture_kfold(args: argparse.Namespace) -> int:
    from motionid.posture import run_posture_kfold

    run_posture_kfold(processed_dir=args.processed, out_dir=args.out, k=args.k, n_val=args.n_val, seed=args.seed, cov_rank=args.cov_rank)
    return 0


def cmd_export_embeddings(args: argparse.Namespace) -> int:
    from motionid.r2 import export_embeddings

    for d in args.kfold_dirs:
        export_embeddings(processed_dir=args.processed, kfold_dir=d, checkpoint=args.checkpoint, k=args.k, n_val=args.n_val, seed=args.seed)
    return 0


def cmd_fusion(args: argparse.Namespace) -> int:
    from motionid.r2 import run_fusions

    run_fusions(pairs=[p.split(",") for p in args.pairs], out=args.out, k=args.k)
    return 0


def cmd_cross_condition(args: argparse.Namespace) -> int:
    from motionid.r2 import cross_condition

    neural = dict(x.split("=", 1) for x in args.neural)
    if args.enrol_2x2:
        from motionid.r2 import cross_condition_2x2

        cross_condition_2x2(processed_dir=args.processed, neural=neural, posture_dir=args.posture_dir or None, out=args.out,
                            k=args.k, n_val=args.n_val, seed=args.seed, n_enrol=args.n_enrol, reps=args.reps)
        return 0
    cross_condition(processed_dir=args.processed, neural=neural, posture_dir=args.posture_dir or None, out=args.out,
                    k=args.k, n_val=args.n_val, seed=args.seed)
    return 0


def cmd_paired(args: argparse.Namespace) -> int:
    from motionid.r2 import paired

    res = paired(a=args.a, b=args.b, n_boot=args.n_boot, seed=0, k=args.k)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_fold"}, indent=2))
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="motionid")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synth-probe", help="synthetic identities: bone-length probe before vs after")
    p.add_argument("--identities", type=int, default=8)
    p.add_argument("--contents", type=int, default=6)
    p.add_argument("--frames", type=int, default=180)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="")
    p.add_argument("--json", type=str, default="")
    p.set_defaults(func=cmd_synth_probe)

    p = sub.add_parser("canonicalize", help="canonicalize a single (T,J,3) .npy/.npz clip")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(func=cmd_canonicalize_file)

    p = sub.add_parser("probe", help="run bone-length identity probe on a windows npz")
    p.add_argument("input")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_probe_npz)

    p = sub.add_parser(
        "prepare-beat2",
        help="BEAT2 → speaker-disjoint canonical windows + clip pairs",
    )
    p.add_argument("--beat2", type=str, default=str(DEFAULT_BEAT2_ROOT))
    p.add_argument("--out", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--smplx", type=str, default=str(DEFAULT_SMPLX_NEUTRAL))
    p.add_argument("--n-joints", type=int, default=22)
    p.add_argument("--n-val", type=int, default=4)
    p.add_argument("--n-test", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-clips", type=int, default=0, help="debug cap; 0 = all clips")
    p.add_argument("--person-betas", action="store_true",
                   help="ablation only: FK with each person's betas (leaks shape via bone directions)")
    p.add_argument("--hands-only", action="store_true",
                   help="55 joints with root/body/jaw/eye rotations zeroed: fingers move in a fixed wrist frame")
    p.add_argument("--min-energy", type=float, default=None, help="override the window motion-energy gate (0 keeps all)")
    p.set_defaults(func=cmd_prepare_beat2)

    p = sub.add_parser(
        "beat2-probe",
        help="bone-length identity probe on real BEAT2 before vs after canonicalize",
    )
    p.add_argument("--beat2", type=str, default=str(DEFAULT_BEAT2_ROOT))
    p.add_argument("--smplx", type=str, default=str(DEFAULT_SMPLX_NEUTRAL))
    p.add_argument("--n-joints", type=int, default=22)
    p.add_argument("--clips-per-speaker", type=int, default=6)
    p.add_argument("--max-windows-per-clip", type=int, default=8)
    p.add_argument("--person-betas", action="store_true", help="probe the old person-betas pipeline (expected to FAIL rest_shape)")
    p.add_argument("--bones", type=str, default="all", choices=("all", "hands"),
                   help="hands = finger bones only (lengths) and wrist-relative finger rest positions (directions)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=str, default="")
    p.set_defaults(func=cmd_beat2_probe)

    p = sub.add_parser("train-e1", help="train ST-GCN identity encoder (InfoNCE, speaker-disjoint val)")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "e1"))
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--n-speakers", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=100)
    p.set_defaults(func=cmd_train_e1)

    p = sub.add_parser("kfold", help="speaker-disjoint k-fold: E1 vs EMAGE vs mean-pose on all speakers")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "kfold"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-baselines", action="store_true", help="only train/eval E1 (baselines already in another run)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.0, help="joint jitter std in metres")
    p.add_argument("--speed-min", type=float, default=1.0, help="<1 enables random temporal stretch")
    p.add_argument("--mirror", action="store_true", help="random left/right mirroring")
    p.add_argument("--checkpoint", type=str, default="last", choices=("last", "best"),
                   help="which per-fold checkpoint to evaluate (last epoch is the official choice)")
    p.add_argument("--train-seed", type=int, default=0, help="replicate index: changes training randomness, not the folds")
    p.add_argument("--arch", type=str, default="stgcn", choices=("stgcn", "stats", "pdnet"),
                   help="stgcn = E1; stats = posture-only MLP on window mean/std; pdnet = posture MLP + ST-GCN movement residual")
    p.add_argument("--input-mode", type=str, default="full", choices=INPUT_MODES,
                   help="step 3 ablation: shuffle = permute frames per window, static = mean pose only")
    p.set_defaults(func=cmd_kfold)

    p = sub.add_parser("kfold-stats", help="step 3: no-network joint mean/std baselines on the same k-folds")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "kfold_stats"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=100)
    p.set_defaults(func=cmd_kfold_stats)

    p = sub.add_parser("eval-e1", help="identity-disjoint EER/AUC/DET on a split")
    p.add_argument("ckpt")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=str, default="")
    p.set_defaults(func=cmd_eval_e1)

    p = sub.add_parser(
        "eval-e2",
        help="frozen EMAGE FGD (+ pose6d mean) as identity verifiers",
    )
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "e2"))
    p.add_argument("--emage-root", type=str, default=str(DEFAULT_EMAGE_ROOT))
    p.add_argument("--splits", type=str, default="val,test")
    p.add_argument("--methods", type=str, default="emage,pose6d_mean")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_eval_e2)

    p = sub.add_parser(
        "eval-e3",
        help="enrol 1 clip per person, identify among N (rank-1 vs chance 1/N)",
    )
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--e1-ckpt", type=str, default=str(DEFAULT_RUNS / "e1" / "last.pt"))
    p.add_argument("--e2-dir", type=str, default=str(DEFAULT_RUNS / "e2"))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "e3"))
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--enrol", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_eval_e3)

    p = sub.add_parser(
        "eval-e4",
        help="frozen E1 on real vs generated motion + real/fake domain probe",
    )
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--gen-dir", type=str, default=str(DEFAULT_GEN_DIR / "npz"))
    p.add_argument("--e1-ckpt", type=str, default=str(DEFAULT_RUNS / "e1" / "last.pt"))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "e4"))
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_eval_e4)
    p = sub.add_parser("posture-analysis", help="step 2: E1+LDA score fusion and per-body-part LDA on the k-folds")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--runs", type=str, default=str(DEFAULT_RUNS))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "posture_analysis"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_posture_analysis)

    gen_default = str(DEFAULT_GEN_DIR.parent / "emage_default_id" / "npz")
    p = sub.add_parser("e4-kfold", help="E4 per fold (real-real, gen-gen, real-gen, domain AUC) for a k-fold run")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--gen-dir", type=str, default=gen_default)
    p.add_argument("--kfold-dir", type=str, default=str(DEFAULT_RUNS / "kfold"))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "e4_kfold"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_e4_kfold)

    p = sub.add_parser("grl-kfold", help="domain-adversarial E1 (gradient reversal), train-speaker generations only")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--gen-dir", type=str, default=gen_default)
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "grl_kfold"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--lambda-max", type=float, default=1.0)
    p.add_argument("--domain-batch", type=int, default=32)
    p.add_argument("--clip-windows", type=int, default=1, help=">1 = v2: balanced clip-level domain samples")
    p.add_argument("--head-hidden", type=int, default=64)
    p.add_argument("--head-lr-mult", type=float, default=1.0)
    p.set_defaults(func=cmd_grl_kfold)

    p = sub.add_parser("e4-whose-identity", help="nearest real speaker for each generated clip (E1 space)")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--gen-dir", type=str, default=gen_default)
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_RUNS / "e1" / "last.pt"))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "e4_whose_identity"))
    p.add_argument("--generator-speaker", type=int, default=2, help="EMAGE release was trained on BEAT2 speaker 2 (scott)")
    p.set_defaults(func=cmd_e4_whose)
    p = sub.add_parser("kfold-reeval", help="re-score existing k-fold runs with best.pt (val-selected) or last.pt")
    p.add_argument("kfold_dirs", nargs="+")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--checkpoint", type=str, default="best", choices=("best", "last"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_kfold_reeval)
    p = sub.add_parser("posture-kfold", help="round 2: posture baselines (LDA/WCCN/PLDA/PCA-LDA/window-LDA x feature sets), val-selected")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--out", type=str, default=str(DEFAULT_RUNS / "r2_posture"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="fold seed")
    p.add_argument("--cov-rank", type=int, default=12)
    p.set_defaults(func=cmd_posture_kfold)

    p = sub.add_parser("export-embeddings", help="per-fold val/test clip + test window embeddings of k-fold runs")
    p.add_argument("kfold_dirs", nargs="+")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--checkpoint", type=str, default="best", choices=("best", "last"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="fold seed of the runs")
    p.set_defaults(func=cmd_export_embeddings)

    p = sub.add_parser("fusion-valsel", help="two-component late fusion, weight chosen per fold on val")
    p.add_argument("pairs", nargs="+", help="'neural:<dir>,posture:<dir>' (posture:<dir>:lda for the fixed LDA|ms)")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=cmd_fusion)

    p = sub.add_parser("cross-condition", help="round 2 C: same- vs cross-condition EER on fixed-length segments")
    p.add_argument("--processed", type=str, default=str(DEFAULT_PROCESSED))
    p.add_argument("--neural", nargs="*", default=[], help="name=<kfold dir with emb_best.npz>")
    p.add_argument("--posture-dir", type=str, default="")
    p.add_argument("--enrol-2x2", action="store_true", help="enrol condition x test condition with speaker templates")
    p.add_argument("--n-enrol", type=int, default=10)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_cross_condition)

    p = sub.add_parser("paired", help="round 2 D: paired comparison a vs b over folds (sign test + speaker bootstrap)")
    p.add_argument("--a", nargs="+", required=True, help="one source per fold seed")
    p.add_argument("--b", nargs="+", required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", type=str, required=True)
    p.set_defaults(func=cmd_paired)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
