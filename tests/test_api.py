import json
from pathlib import Path

import numpy as np
import pytest

if not Path("models/model.joblib").exists():
    pytest.skip("no model - run `python -m src.train` first", allow_module_level=True)

from fastapi.testclient import TestClient

from api.main import app
from src.entropy import UNCERTAIN_THRESHOLD_BITS

client = TestClient(app)


@pytest.fixture
def signal():
    rng = np.random.default_rng(0)
    i, q = rng.normal(size=(2, 128))
    return {"i": i.tolist(), "q": q.tolist()}


def test_valid_signal(signal):
    response = client.post("/classify", json=signal)
    assert response.status_code == 200
    body = response.json()

    probabilities = [p["probability"] for p in body["predictions"]]
    assert len(probabilities) == 3
    assert probabilities == sorted(probabilities, reverse=True)
    assert 0 <= body["entropy_bits"] <= np.log2(11)
    assert body["uncertain"] == (body["entropy_bits"] > UNCERTAIN_THRESHOLD_BITS)


def test_louder_signal_gets_the_same_answer(signal):
    louder = {key: [10 * value for value in values] for key, values in signal.items()}
    first = client.post("/classify", json=signal).json()
    second = client.post("/classify", json=louder).json()
    assert first["predictions"][0]["modulation"] == second["predictions"][0]["modulation"]
    assert first["entropy_bits"] == pytest.approx(second["entropy_bits"], abs=1e-6)


def test_wrong_length(signal):
    signal["i"] = signal["i"][:-1]
    response = client.post("/classify", json=signal)
    assert response.status_code == 422
    assert "128" in response.text


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_and_infinity(signal, bad):
    signal["q"][5] = bad
    # json.dumps writes NaN, which the test client's own json= option refuses
    response = client.post(
        "/classify", content=json.dumps(signal), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert "finite" in response.text


def test_all_zeros():
    response = client.post("/classify", json={"i": [0.0] * 128, "q": [0.0] * 128})
    assert response.status_code == 422
    assert "no energy" in response.text


def test_extreme_values():
    response = client.post("/classify", json={"i": [1e308] * 128, "q": [1e308] * 128})
    assert response.status_code == 422
