from pathlib import Path

import numpy as np
import pytest

from src.build_features import FEATURES_PATH
from src.softmax_report import compare, load_scaled_sample
from src.softmax_scratch import ScratchSoftmaxRegression, softmax


@pytest.fixture
def small_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(110, 4))
    y = np.arange(110) % 11
    return X, y


def test_gradient_matches_numerical_gradient(small_data):
    X, y = small_data
    rng = np.random.default_rng(1)
    Y = np.eye(11)[y]
    W, b = rng.normal(size=(4, 11)), rng.normal(size=11)
    model = ScratchSoftmaxRegression(l2=0.3)
    _, dW, db = model.loss_and_gradients(X, Y, W, b)

    step = 1e-5
    for values, gradient in [(W, dW), (b, db)]:
        numerical = np.zeros_like(values)
        for index in np.ndindex(values.shape):
            original = values[index]
            values[index] = original + step
            loss_up = model.loss_and_gradients(X, Y, W, b)[0]
            values[index] = original - step
            loss_down = model.loss_and_gradients(X, Y, W, b)[0]
            values[index] = original
            numerical[index] = (loss_up - loss_down) / (2 * step)
        np.testing.assert_allclose(gradient, numerical, atol=1e-8)


def test_probabilities_sum_to_one_even_for_huge_scores():
    P = softmax(np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]]))
    assert np.isfinite(P).all()
    np.testing.assert_allclose(P.sum(axis=1), 1.0)


def test_starting_loss_is_ln_11(small_data):
    model = ScratchSoftmaxRegression(n_iters=1).fit(*small_data)
    assert model.losses[0] == pytest.approx(np.log(11))


def test_fit_lowers_loss_and_is_deterministic(small_data):
    first = ScratchSoftmaxRegression(n_iters=200).fit(*small_data)
    second = ScratchSoftmaxRegression(n_iters=200).fit(*small_data)
    assert first.losses[-1] < first.losses[0]
    np.testing.assert_array_equal(first.W, second.W)


def test_bad_input_is_rejected(small_data):
    X, y = small_data
    with pytest.raises(ValueError):
        ScratchSoftmaxRegression(learning_rate=0)
    with pytest.raises(ValueError):
        ScratchSoftmaxRegression().fit(np.full_like(X, np.nan), y)
    with pytest.raises(ValueError):
        ScratchSoftmaxRegression().fit(X, y[:-1])
    with pytest.raises(ValueError):
        ScratchSoftmaxRegression().predict(X)


@pytest.mark.skipif(
    not Path(FEATURES_PATH).exists(),
    reason="features not found - run `python -m src.build_features` first",
)
def test_agrees_with_sklearn():
    result = compare(load_scaled_sample(), C=0.01, n_iters=1000)
    assert result["agreement"] >= 0.98
