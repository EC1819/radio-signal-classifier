Radio Signal Classifier
I'm a CS student building my first ML portfolio project. I'm learning, so:

Rules
Before changing anything, tell me your plan in a few sentences and wait for my OK.
Explain new code in plain language after you write it.
Do not rewrite files I wrote myself unless I ask. My files:
src/load_data.py
src/logistic_scratch.py (all of it)
(add yours here each day)
Keep code simple and readable. Use only NumPy, pandas, matplotlib, SciPy,
scikit-learn, FastAPI, Uvicorn, pytest and httpx2 (for API tests). Ask before adding any other library.

Never use the test set for tuning or model choice.
The test set has been used twice (v1 and v2). Do not use it again.
Use validation rows only for the "uncertain" threshold and error analysis.
Get every split from src/split.py.
Use the virtual environment in .venv.
Run scripts from the project root as modules, e.g. python -m src.train.
Layout
data/: dataset, features.csv (v1) and features_v2.csv (not in git)
models/: model.joblib (v2) and model_v1.joblib (not in git)
notebooks/: one notebook per day
src/: reusable code
api/: FastAPI app
tests/: pytest tests
figures/: charts and result tables for the README (v1 copies in figures/v1/)
docs/: interview notes