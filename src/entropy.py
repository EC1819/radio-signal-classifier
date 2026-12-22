"""Prediction entropy: how unsure is the model, in bits?"""
import numpy as np

# Chosen on validation data in src/uncertainty.py: the largest limit where
# answered signals are at least 80% correct. Above it, the answer is "uncertain".
UNCERTAIN_THRESHOLD_BITS = 2.72


def entropy_bits(probabilities):
    """Entropy of each row: 0 = certain, log2(11) = 3.46 = all classes equally likely."""
    P = np.asarray(probabilities, dtype=np.float64)
    logs = np.log2(P, out=np.zeros_like(P), where=P > 0)  # 0 * log(0) counts as 0
    # abs() only turns -0.0 into 0.0
    return np.abs(-np.sum(P * logs, axis=1))


def choose_threshold(entropy, correct, target_accuracy):
    """Largest entropy limit (2 decimals) whose answered signals reach the target.

    Signals with entropy above the limit are called "uncertain".
    """
    for limit in np.arange(350, 0, -1) / 100:
        answered = entropy <= limit
        if answered.any() and correct[answered].mean() >= target_accuracy:
            return float(limit)
    raise ValueError("no threshold reaches the target accuracy")
