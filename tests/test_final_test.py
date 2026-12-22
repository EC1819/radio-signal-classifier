import numpy as np

from src.final_test import bootstrap_difference


def test_bootstrap_is_paired():
    # v2 is right exactly where v1 is, so every paired sample must differ by 0
    correct = np.array([True, False] * 200)
    np.testing.assert_array_equal(bootstrap_difference(correct, correct), [0, 0])


def test_bootstrap_interval_contains_the_real_difference():
    v1 = np.array([True] * 50 + [False] * 50)
    v2 = np.array([True] * 70 + [False] * 30)
    low, high = bootstrap_difference(v1, v2)
    assert 0 < low < 0.2 < high
