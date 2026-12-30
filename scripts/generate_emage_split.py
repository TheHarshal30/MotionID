"""Generate EMAGE motion npz from BEAT2 wavs. Run with the PantoMatrix conda env, cwd that repo."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="/mnt/disk1/vaishnavi/motionid/processed/manifest.json")
    parser.add_argument("--wav-root", default="/mnt/disk1/sai/BEAT2/beat_english_v2.0.0/wave16k")
    parser.add_argument("--split", default="test")
    parser.add_argument("--save-folder", default="/mnt/disk1/vaishnavi/motionid/generated/emage/npz")
    parser.add_argument("--panto", default="/mnt/disk1/sai/explore_emage/PantoMatrix")
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0, help="process recs[shard::num_shards]")
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    os.chdir(args.panto)
    if args.panto not in sys.path:
        sys.path.insert(0, args.panto)

    import numpy as np
    import torch
    import torch.nn.functional as F
    import librosa
    from models.emage_audio import EmageAudioModel, EmageVQVAEConv, EmageVAEConv, EmageVQModel

    recs = [c for c in json.loads(Path(args.manifest).read_text())["clips"] if args.split == "all" or c["split"] == args.split]
    recs = recs[args.shard :: args.num_shards]
    if args.max_clips:
        recs = recs[: args.max_clips]
    wav_root = Path(args.wav_root)
    save = Path(args.save_folder)
    save.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} n_clips={len(recs)}", flush=True)
    face_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/face").to(device)
    upper_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/upper").to(device)
    lower_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/lower").to(device)
    hands_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/hands").to(device)
    global_motion_ae = EmageVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/global").to(device)
    motion_vq = EmageVQModel(
        face_model=face_motion_vq,
        upper_model=upper_motion_vq,
        lower_model=lower_motion_vq,
        hands_model=hands_motion_vq,
        global_model=global_motion_ae,
    ).to(device)
    motion_vq.eval()
    model = EmageAudioModel.from_pretrained("H-Liu1997/emage_audio").to(device)
    model.eval()
    sr, pose_fps = model.cfg.audio_sr, model.cfg.pose_fps

    def generate_one(audio_path: str, out_path: Path) -> None:
        audio, _ = librosa.load(audio_path, sr=sr)
        audio = torch.from_numpy(audio).to(device).unsqueeze(0)
        speaker_id = torch.zeros(1, 1).long().to(device)
        trans0 = torch.zeros(1, 1, 3).to(device)
        with torch.no_grad():
            latent_dict = model.inference(audio, speaker_id, motion_vq, masked_motion=None, mask=None)
            face_latent = latent_dict["rec_face"] if model.cfg.lf > 0 and model.cfg.cf == 0 else None
            upper_latent = latent_dict["rec_upper"] if model.cfg.lu > 0 and model.cfg.cu == 0 else None
            hands_latent = latent_dict["rec_hands"] if model.cfg.lh > 0 and model.cfg.ch == 0 else None
            lower_latent = latent_dict["rec_lower"] if model.cfg.ll > 0 and model.cfg.cl == 0 else None
            face_index = torch.max(F.log_softmax(latent_dict["cls_face"], dim=2), dim=2)[1] if model.cfg.cf > 0 else None
            upper_index = torch.max(F.log_softmax(latent_dict["cls_upper"], dim=2), dim=2)[1] if model.cfg.cu > 0 else None
            hands_index = torch.max(F.log_softmax(latent_dict["cls_hands"], dim=2), dim=2)[1] if model.cfg.ch > 0 else None
            lower_index = torch.max(F.log_softmax(latent_dict["cls_lower"], dim=2), dim=2)[1] if model.cfg.cl > 0 else None
            all_pred = motion_vq.decode(
                face_latent=face_latent,
                upper_latent=upper_latent,
                lower_latent=lower_latent,
                hands_latent=hands_latent,
                face_index=face_index,
                upper_index=upper_index,
                lower_index=lower_index,
                hands_index=hands_index,
                get_global_motion=True,
                ref_trans=trans0[:, 0],
            )
        motion_pred = all_pred["motion_axis_angle"].cpu().numpy().reshape(-1, 165)
        face_pred = all_pred["expression"].cpu().numpy().reshape(-1, 100)
        trans_pred = all_pred["trans"].cpu().numpy().reshape(-1, 3)
        t = motion_pred.shape[0]
        np.savez(
            out_path,
            betas=np.zeros((300,), dtype=np.float32),
            poses=motion_pred.astype(np.float32),
            expressions=face_pred.astype(np.float32),
            trans=trans_pred.astype(np.float32),
            model="smplx2020",
            gender="neutral",
            mocap_frame_rate=np.int32(30),
        )
        del audio, all_pred
        if device.type == "cuda":
            torch.cuda.empty_cache()

    done = 0
    for i, rec in enumerate(recs):
        wav = wav_root / f"{rec['stem']}.wav"
        out = save / f"{rec['stem']}_output.npz"
        if out.is_file():
            done += 1
            continue
        if not wav.is_file():
            print(f"missing wav {wav}", flush=True)
            continue
        generate_one(str(wav), out)
        done += 1
        if (i + 1) % 5 == 0 or i + 1 == len(recs):
            print(f"generated {i + 1}/{len(recs)}", flush=True)
    print(f"wrote/skipped {done} files under {save}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
