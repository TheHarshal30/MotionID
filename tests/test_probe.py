from motionid.pipeline import PipelineConfig, process_clips
from motionid.probe import run_bone_length_probe
from motionid.synth import synthesize_dataset


def test_bone_length_probe_collapses_after_canonicalization():
    raw = synthesize_dataset(n_identities=8, n_contents=6, frames=150, seed=0)
    before = run_bone_length_probe(raw["joints"], raw["speaker_ids"], seed=0)
    assert before.passes_morphology_present(), before

    joints, speakers, _ = process_clips(
        raw["joints"],
        raw["speaker_ids"],
        raw["content_ids"],
        PipelineConfig(),
    )
    after = run_bone_length_probe(joints, speakers, seed=0)
    assert after.passes_morphology_removed(), after
    assert after.accuracy < before.accuracy
