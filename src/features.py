import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

# RadioML scales every signal so its mean amplitude is 1/128
TARGET_MEAN_AMPLITUDE = 1 / 128

FFT_SIZE = 512
AUTOCORRELATION_LAGS = [1, 2, 4, 8, 16]
AMPLITUDE_PERCENTILES = [10, 25, 50, 75, 90]

# Which columns belong to which idea, used by the ablation study
FEATURE_GROUPS = {
    "v1": [
        "amplitude_std", "amplitude_skew", "amplitude_kurtosis", "amplitude_peak_ratio",
        "phase_mean", "phase_std", "phase_skew", "phase_kurtosis",
        "frequency_mean", "frequency_std", "frequency_skew", "frequency_kurtosis",
    ],
    "cumulants": ["moment_z2", "moment_z4", "cumulant_c40", "cumulant_c42"],
    "spectral peaks": ["fft_peak_z1", "fft_peak_z2", "fft_peak_z4"],
    "signal shape": [
        "spectral_centroid", "spectral_bandwidth", "spectral_flatness",
        *[f"autocorrelation_{lag}" for lag in AUTOCORRELATION_LAGS],
        *[f"amplitude_q{percentile}" for percentile in AMPLITUDE_PERCENTILES],
    ],
}


def normalize_signals(X):
    """Scale each signal in a (n_signals, 2, 128) array to mean amplitude 1/128.

    An all-zero signal has no scale to fix, so it is returned as zeros.
    """
    X = np.asarray(X, dtype=np.float64)
    mean_amplitude = np.hypot(X[:, 0, :], X[:, 1, :]).mean(axis=1)
    safe_mean = np.where(mean_amplitude > 0, mean_amplitude, 1.0)
    return X * (TARGET_MEAN_AMPLITUDE / safe_mean)[:, None, None]


def amplitude_features(x):

    I = x[0]
    Q = x[1]

    amplitude = np.sqrt(I**2 + Q**2)

    amplitude_mean = np.mean(amplitude)
    amplitude_std = np.std(amplitude)
    amplitude_skew = skew(amplitude)
    amplitude_kurtosis = kurtosis(amplitude)
    amplitude_peak_ratio = amplitude.max()/ (amplitude_mean)


    return {
        "amplitude_std": amplitude_std,
        "amplitude_skew": amplitude_skew,
        "amplitude_kurtosis": amplitude_kurtosis,
        "amplitude_peak_ratio": amplitude_peak_ratio
    }


def phase_features(x):

    I = x[0]
    Q = x[1]

    phase = np.arctan2(Q, I)

    return {
        "phase_mean": np.mean(phase),
        "phase_std": np.std(phase),
        "phase_skew": skew(phase),
        "phase_kurtosis": kurtosis(phase)
    }


def frequency_features(x):

    I = x[0]
    Q = x[1]

    phase = np.arctan2(Q, I)
    frequency = np.diff(np.unwrap(phase))

    return {
        "frequency_mean": np.mean(frequency),
        "frequency_std": np.std(frequency),
        "frequency_skew": skew(frequency),
        "frequency_kurtosis": kurtosis(frequency)
    }


def unit_power_signals(X):
    """Turn (n_signals, 2, 128) I/Q data into complex z = I + jQ with mean |z|^2 = 1."""
    z = X[:, 0, :] + 1j * X[:, 1, :]
    power = np.mean(np.abs(z) ** 2, axis=1, keepdims=True)
    return z / np.sqrt(np.where(power > 0, power, 1.0))


def cumulant_features(z):
    """Moments and cumulants: they describe the shape of the constellation.

    The magnitudes ignore the unknown starting phase of the signal.
    """
    m20 = np.mean(z**2, axis=1)
    m40 = np.mean(z**4, axis=1)
    m42 = np.mean(np.abs(z) ** 4, axis=1)
    power = np.mean(np.abs(z) ** 2, axis=1)

    return {
        "moment_z2": np.abs(m20),
        "moment_z4": np.abs(m40),
        "cumulant_c40": np.abs(m40 - 3 * m20**2),
        "cumulant_c42": m42 - np.abs(m20) ** 2 - 2 * power**2,
    }


def spectral_peak_features(z):
    """Tallest FFT peak of z, z^2 and z^4, divided by the signal length.

    A carrier frequency offset only moves a peak sideways, so its height
    survives. FFT_SIZE is longer than the signal to get a finer frequency grid,
    so a peak is not missed when it falls between two bins.
    """
    n_samples = z.shape[1]
    return {
        f"fft_peak_z{power}": np.abs(np.fft.fft(z**power, n=FFT_SIZE, axis=1)).max(axis=1)
        / n_samples
        for power in (1, 2, 4)
    }


def signal_shape_features(z):
    """Spectrum shape, autocorrelation and amplitude quantiles."""
    n_samples = z.shape[1]
    spectrum = np.abs(np.fft.fft(z, axis=1)) ** 2 + 1e-12  # tiny value avoids log(0)
    share = spectrum / spectrum.sum(axis=1, keepdims=True)
    frequency = np.fft.fftfreq(n_samples)  # cycles per sample, -0.5 to 0.5

    centroid = share @ frequency
    variance = np.sum(share * (frequency - centroid[:, None]) ** 2, axis=1)

    features = {
        "spectral_centroid": centroid,
        "spectral_bandwidth": np.sqrt(variance),
        # 1 for a perfectly flat (noise-like) spectrum, near 0 for a pure tone
        "spectral_flatness": np.exp(np.mean(np.log(spectrum), axis=1))
        / np.mean(spectrum, axis=1),
    }
    for lag in AUTOCORRELATION_LAGS:
        features[f"autocorrelation_{lag}"] = np.abs(
            np.mean(z[:, lag:] * np.conj(z[:, :-lag]), axis=1)
        )
    quantiles = np.percentile(np.abs(z), AMPLITUDE_PERCENTILES, axis=1)
    for percentile, values in zip(AMPLITUDE_PERCENTILES, quantiles):
        features[f"amplitude_q{percentile}"] = values
    return features


def extract_all_features(X):

    X = normalize_signals(X)
    z = unit_power_signals(X)

    I = X[:, 0, :]
    Q = X[:, 1, :]

    amplitude = np.sqrt(I**2 + Q**2)
    phase = np.arctan2(Q, I)
    frequency = np.diff(np.unwrap(phase, axis=1), axis=1)

    # All-zero signals would divide by zero, so use 1 for them instead
    amplitude_mean = np.mean(amplitude, axis=1)
    amplitude_mean = np.where(amplitude_mean > 0, amplitude_mean, 1.0)

    features = pd.DataFrame({
        "amplitude_std": np.std(amplitude, axis=1),
        "amplitude_skew": skew(amplitude, axis=1),
        "amplitude_kurtosis": kurtosis(amplitude, axis=1),
        "amplitude_peak_ratio": np.max(amplitude, axis=1) / amplitude_mean,

        "phase_mean": np.mean(phase, axis=1),
        "phase_std": np.std(phase, axis=1),
        "phase_skew": skew(phase, axis=1),
        "phase_kurtosis": kurtosis(phase, axis=1),

        "frequency_mean": np.mean(frequency, axis=1),
        "frequency_std": np.std(frequency, axis=1),
        "frequency_skew": skew(frequency, axis=1),
        "frequency_kurtosis": kurtosis(frequency, axis=1),

        **cumulant_features(z),
        **spectral_peak_features(z),
        **signal_shape_features(z),
    })

    # Skew and kurtosis are undefined for a perfectly constant signal
    return features.fillna(0.0)
