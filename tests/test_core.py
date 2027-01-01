import numpy as np

from engine import combine, features, hybrid, profiles, top_positive
from train import position


def test_rrf():
    ids, r = combine([[1, 3], [3], [2], [], [], [2]])
    assert list(ids) == [1, 2, 3]
    assert np.allclose(hybrid(r), [0.2 / 31, 0.5 / 31, 0.2 / 32 + 0.3 / 31])


def test_interests():
    z = np.array([[1.0, 0], [1.0, 0], [0, 1]])
    q = profiles(z)
    assert q.shape == (2, 2) and np.allclose(np.linalg.norm(q, axis=1), 1)


def test_features():
    _, r = combine([[0], [], [0], [], [], []])
    X, names = features(r, np.array([7]), np.eye(2)[:1], np.empty((0, 2)), 1, 0)
    assert X.shape == (1, 44) and np.isfinite(X).all()
    assert X[0, names.index("CF_Rank")] == 101
    assert X[0, names.index("Source_Count")] == 2


def test_unknown_target():
    assert position(np.array([3, 4]), -1) == 101
    assert position(np.array([3, 4]), 4) == 2
    assert top_positive(np.array([0, 0.1, 0.1, 0.9])).tolist() == [3, 1, 2]
