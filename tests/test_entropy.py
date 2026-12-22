import numpy as np
import pytest

from src.entropy import choose_threshold, entropy_bits


def test_entropy_of_certain_and_uniform_predictions():
    certain = np.eye(11)[:1]
    uniform = np.full((1, 11), 1 / 11)
    assert entropy_bits(certain)[0] == 0
    assert entropy_bits(uniform)[0] == pytest.approx(np.log2(11))


def test_threshold_is_the_largest_that_meets_the_target():
    entropy = np.array([0.5, 1.0, 1.5, 2.0])
    correct = np.array([True, True, True, False])
    assert choose_threshold(entropy, correct, 0.9) == 1.99
    assert choose_threshold(entropy, correct, 0.75) == 3.5
