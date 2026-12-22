"""One place that decides which rows are train, validation, test and tuning."""
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42


def split_indices(mods, snrs):
    """Return row numbers for each part of the data.

    test  : the same 20% as v1. Only src/final_test.py may use it.
    val   : 10% of the rest. Only for the "uncertain" threshold and error study.
    train : everything left. Final models are fitted on this.
    tune  : 20,000 rows taken from train, used for cross-validation.
    """
    strata = np.array([f"{mod}_{snr}" for mod, snr in zip(mods, snrs)])
    rows = np.arange(len(strata))

    rest, test = train_test_split(
        rows, test_size=0.2, stratify=strata, random_state=SEED
    )
    train, val = train_test_split(
        rest, test_size=0.1, stratify=strata[rest], random_state=SEED
    )
    tune, _ = train_test_split(
        train, train_size=20000, stratify=strata[train], random_state=SEED
    )
    return {"train": train, "val": val, "test": test, "tune": tune}
