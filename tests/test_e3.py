import numpy as np

from motionid.e3 import enrolment_vs_n


def test_perfect_embeddings_beat_chance():
    # 4 people, 6 clips each; same vector per person, orthogonal people
    proto = np.eye(4, 8)
    speakers = np.repeat(np.arange(4), 6)
    emb = proto[speakers]
    curve = enrolment_vs_n(emb, speakers, gallery_sizes=[2, 4], n_trials=20, n_enrol=1, seed=0)
    assert curve["2"]["rank1_macro_mean"] == 1.0
    assert curve["4"]["rank1_macro_mean"] == 1.0
    assert abs(curve["4"]["chance"] - 0.25) < 1e-9


def test_identical_people_near_chance():
    rng = np.random.default_rng(0)
    shared = rng.normal(size=(8,))
    speakers = np.repeat(np.arange(3), 8)
    emb = np.broadcast_to(shared, (len(speakers), 8)).copy()
    curve = enrolment_vs_n(emb, speakers, gallery_sizes=[3], n_trials=50, n_enrol=1, seed=1)
    # all gallery vectors identical → argmax is arbitrary; should not be perfect
    assert curve["3"]["rank1_macro_mean"] < 0.9
    assert abs(curve["3"]["chance"] - 1 / 3) < 1e-9
