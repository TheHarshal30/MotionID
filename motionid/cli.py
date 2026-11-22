"""CLI: synthesize a morphology-leak check, or canonicalize pose files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from motionid.canonicalize import CanonicalizeConfig, canonicalize
from motionid.io import load_joint_sequence, load_windows, save_windows
from motionid.pipeline import PipelineConfig, process_clips
from motionid.probe import ProbeResult, run_bone_length_probe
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
