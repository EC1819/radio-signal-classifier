import warnings

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.features import (
    FEATURE_GROUPS,
    amplitude_features,
    extract_all_features,
    frequency_features,
    normalize_signals,
    phase_features,
    spectral_peak_features,
    cumulant_features,
)
from src.split import split_indices


@pytest.fixture
def signals():
    rng = np.random.default_rng(0)
    return rng.normal(size=(20, 2, 128))


def test_normalize_sets_mean_amplitude(signals):
    X = normalize_signals(signals)
    amplitude = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    np.testing.assert_allclose(amplitude.mean(axis=1), 1 / 128)


def test_scaling_a_signal_does_not_change_features(signals):
    np.testing.assert_allclose(
        extract_all_features(signals * 10),
        extract_all_features(signals),
        rtol=1e-7, atol=1e-9,
    )


def test_single_signal_matches_batch(signals):
    batch = extract_all_features(signals)
    for i in range(len(signals)):
        single = extract_all_features(signals[i:i + 1])
        np.testing.assert_allclose(single.iloc[0], batch.iloc[i], rtol=1e-9, atol=1e-12)


def test_v1_single_signal_functions_match_batch(signals):
    batch = extract_all_features(signals)
    normalized = normalize_signals(signals)
    for i, x in enumerate(normalized):
        single = {**amplitude_features(x), **phase_features(x), **frequency_features(x)}
        for name, value in single.items():
            assert value == pytest.approx(batch.loc[i, name])


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_zero_and_constant_signals_give_finite_features(value):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # scipy warns on constant data
        features = extract_all_features(np.full((1, 2, 128), value))
    assert np.isfinite(features.to_numpy()).all()


def test_splits_do_not_overlap_and_test_matches_v1():
    mods = np.repeat(["A", "B"], 20000)
    snrs = np.tile([0, 10], 20000)
    parts = split_indices(mods, snrs)
    train, val, test = (set(parts[name]) for name in ["train", "val", "test"])

    assert len(train) + len(val) + len(test) == len(mods)
    assert not (train & val or train & test or val & test)
    assert set(parts["tune"]) <= train

    # The exact call v1 used
    strata = [f"{m}_{s}" for m, s in zip(mods, snrs)]
    _, v1_test = train_test_split(
        np.arange(len(mods)), test_size=0.2, stratify=strata, random_state=42
    )
    assert test == set(v1_test)


def test_feature_groups_cover_every_column(signals):
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert sorted(grouped) == sorted(extract_all_features(signals).columns)


@pytest.mark.parametrize("order, expected_c40", [(2, 2.0), (4, 1.0), (8, 0.0)])
def test_c40_on_clean_psk_symbols(order, expected_c40):
    # 2, 4 and 8 points on a circle are BPSK, QPSK and 8PSK
    rng = np.random.default_rng(0)
    symbols = np.exp(2j * np.pi * rng.integers(order, size=(1, 100000)) / order)
    c40 = cumulant_features(symbols)["cumulant_c40"][0]
    assert c40 == pytest.approx(expected_c40, abs=0.03)


def test_fft_peak_survives_a_frequency_offset():
    rng = np.random.default_rng(0)
    bpsk = rng.choice([-1.0, 1.0], size=(1, 128)).astype(complex)
    shifted = bpsk * np.exp(2j * np.pi * 0.013 * np.arange(128))

    assert spectral_peak_features(shifted)["fft_peak_z2"][0] > 0.95
    assert cumulant_features(shifted)["moment_z2"][0] < 0.5  # the plain moment does not survive
