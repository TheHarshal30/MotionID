import numpy as np

from motionid.kfold import speaker_kfold


def test_folds_partition_speakers_and_are_disjoint():
    ids = np.repeat(np.arange(1, 26), 3)
    folds = speaker_kfold(ids, k=5, n_val=3, seed=0)
    assert len(folds) == 5
    tests = [s for f in folds for s in f["test"]]
    assert sorted(tests) == list(range(1, 26))
    for f in folds:
        assert len(f["val"]) == 3
        assert not set(f["train"]) & set(f["val"])
        assert not set(f["train"]) & set(f["test"])
        assert not set(f["val"]) & set(f["test"])
        assert len(f["train"]) + len(f["val"]) + len(f["test"]) == 25
