import os

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, FiniteFloat, field_validator, model_validator

from src.entropy import UNCERTAIN_THRESHOLD_BITS, entropy_bits
from src.features import extract_all_features

MODEL_PATH = "models/model.joblib"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        f"No model found at {MODEL_PATH}. Run `python -m src.train` first to train and save it."
    )

app = FastAPI()
model = joblib.load(MODEL_PATH)
model[-1].n_jobs = 1  # one signal at a time is too little work to share between cores


@app.exception_handler(RequestValidationError)
def explain_bad_input(request, error):
    # FastAPI normally repeats the bad input in its reply, but NaN is not valid
    # JSON and would crash the server. Send back only where and why it failed.
    detail = [{key: e[key] for key in ("loc", "msg", "type")} for e in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


class Signal(BaseModel):
    i: list[FiniteFloat]  # FiniteFloat rejects NaN and infinity
    q: list[FiniteFloat]

    @field_validator("i", "q")
    @classmethod
    def check_length(cls, value):
        if len(value) != 128:
            raise ValueError("must have exactly 128 samples")
        return value

    @model_validator(mode="after")
    def check_energy(self):
        with np.errstate(over="ignore"):  # huge values are rejected below
            mean_amplitude = np.hypot(self.i, self.q).mean()
        if mean_amplitude == 0:
            raise ValueError("signal has no energy (all samples are zero)")
        if not 1e-150 < mean_amplitude < 1e150:
            raise ValueError("signal values are too small or too large to process")
        return self


@app.post("/classify")
def classify(signal: Signal):
    X = np.array([[signal.i, signal.q]])
    features = extract_all_features(X)

    # The model remembers which columns it was trained on
    probabilities = model.predict_proba(features[model.feature_names_in_])[0]
    entropy = float(entropy_bits([probabilities])[0])
    top3 = np.argsort(probabilities)[::-1][:3]

    return {
        "predictions": [
            {"modulation": str(model.classes_[i]), "probability": float(probabilities[i])}
            for i in top3
        ],
        "entropy_bits": entropy,
        "uncertain": entropy > UNCERTAIN_THRESHOLD_BITS,
    }
