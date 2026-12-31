# Radio Signal Classifier

Give it a tiny slice of a radio signal, and it says which of 11 modulation types it is (the way the signal carries its information). If it isn't sure, it says "uncertain" instead of guessing.

This was my first machine learning project. I built it once, studied its mistakes, and then built a second version to fix them.

**Python · NumPy · pandas · SciPy · scikit-learn · FastAPI · pytest**

## Results

Both models were scored in one run on the same 44,000 test signals. This was the
test set's **second use**: v1 used it once, and v2 used it once after its features,
model and threshold were fixed.

| Test set | v1 | v2 |
| --- | --- | --- |
| Overall accuracy | 50.0% | **56.3%** |
| Accuracy at SNR ≥ 10 dB | 82.4% | **87.9%** |
| Share of signals answered | 100% | 57.6% |
| Accuracy on answered signals | 50.0% | 79.3% |
| Features | 12 | 32 |
| Training rows | 176,000 | 158,400 |

v2 is **6.26 points** more accurate, with a 95% paired bootstrap interval of 5.92 to
6.61 points. Guessing would score 9.1%. On the signals v2 chose to answer, v1 scores
69.5%, so v2's 79.3% is not only the result of skipping hard signals.

![Accuracy vs. SNR](figures/final_accuracy_vs_snr.png)

SNR is how strong a signal is compared with the noise. At 10 dB or more, a signal is fairly clear.

## How it works

1. **Data:** 220,000 simulated signals from RadioML 2016.10A, at 20 noise levels. Each one is 128 samples of two numbers, I and Q.
2. **Features:** [`src/features.py`](src/features.py) scales every signal to the same volume and turns it into 32 numbers. They describe its amplitude, phase, frequency, symmetry and spectrum.
3. **Model:** a random forest of 200 trees, chosen from seven models with 5-fold cross-validation.
4. **Uncertainty:** the entropy of the 11 probabilities measures how much the model doubts. Above a limit chosen on validation data, the answer is marked "uncertain".
5. **API:** [`api/main.py`](api/main.py) is a FastAPI endpoint that uses the same feature code as the training.

I also wrote binary logistic regression and softmax regression from scratch in NumPy, and checked them against scikit-learn.

## How to run

1. Download RadioML 2016.10A from [DeepSig](https://www.deepsig.ai/datasets) and put `RML2016.10a_dict.pkl` in `data/`.
2. `pip install -r requirements.txt`
3. Build the features: `python -m src.build_features`, producing `data/features_v2.csv`.
4. Train the model: `python -m src.train`
5. `uvicorn api.main:app --reload`
6. Open http://127.0.0.1:8000/docs

Optional: `python -m src.ablation`, `python -m src.compare_models`,
`python -m src.uncertainty` and `python -m src.softmax_report` recreate the studies
below. `pytest` runs the tests. `src/final_test.py` made the v1 vs v2 comparison; it
needs v1's saved model and features, and refuses to run a second time.

Example request to `POST /classify` (each list needs exactly 128 numbers; shortened here for readability):

```json
{
  "i": [0.00707, 0.00568, 0.00419, ...],
  "q": [-0.00196, -0.00397, -0.00594, ...]
}
```

The real response for that signal, a QPSK validation signal at 18 dB (numbers rounded):

```json
{
  "predictions": [
    {"modulation": "QPSK", "probability": 0.9507},
    {"modulation": "8PSK", "probability": 0.0418},
    {"modulation": "QAM16", "probability": 0.0038}
  ],
  "entropy_bits": 0.3246,
  "uncertain": false
}
```

Signals can be at any volume. A wrong length, NaN, infinity or an all-zero signal
returns a 422 error that says what is wrong.

## Project structure

| Folder | What's in it |
|---|---|
| `src/` | Loading, splitting, features, training and the studies below |
| `api/` | The FastAPI endpoint |
| `tests/` | pytest tests for the features, the API and the from-scratch models |
| `notebooks/` | How I explored the data and built version 1, step by step |
| `figures/` | Every chart and result table (version 1 is in `figures/v1/`) |
| `docs/` | My notes on the concepts, in plain language |

## What I learned in v2

- **Better features beat a fancier model.** Going from 12 to 32 features raised the
  same random forest's CV accuracy from 47.5% to 54.6%. Swapping models on those 32
  features gained nothing: the SVM tied with the forest and gradient boosting scored
  slightly lower.

- **Knowing the signal helps you design the feature.** Raising a signal to the 2nd or
  4th power brings out the symmetry of its constellation, which v1's features missed.
  In v2, 8PSK called QPSK at SNR ≥ 10 dB fell from 24.3% to 1.4% on the test set.

- **Some errors come from the data.** WBFM is still called AM-DSB 41% of the time at
  SNR ≥ 10 dB, barely better than v1's 43%. In validation, all 147 of these mistakes
  were nearly constant tones, so there was almost nothing left to tell them apart.

- **"I don't know" is a useful answer, but check who it affects.** Answering only when
  entropy was at most 2.72 bits raised test accuracy from 56.3% to 79.3%, while
  covering 57.6% of signals. The catch is that AM-SSB is almost always marked
  uncertain, even when the signal is clean, because it looks like noise to my features.

- **A probability is not automatically trustworthy.** When the forest was about 75%
  confident, it was right 87% of the time, so it is underconfident. QDA had fair
  accuracy (51.2%) but a very poor log loss (5.95), which accuracy alone would hide.

- **A fair comparison takes planning.** I kept v1's test split, used validation data
  only for the threshold and error study, and scored both models on the same rows. The
  paired bootstrap put the gain at 5.9 to 6.6 points. The threshold aimed for 80% and
  got 79.3% on the test set, a reminder that validation scores are only estimates.

- **Gradient descent can look finished before it is.** My softmax regression matched
  scikit-learn on 99.6% of predictions with a strong penalty, but only 92.8% with a
  weaker one after the same 3,000 steps, because it had not fully converged.

## The studies behind it

<details>
<summary><b>Results for each signal type, and the main mistakes</b></summary>

| Class (test, all SNRs) | v1 | v2 | v2 answered | v2 accuracy when answered |
| --- | --- | --- | --- | --- |
| 8PSK | 33.8% | 47.7% | 54.83% | 84.9% |
| AM-DSB | 58.1% | 58.6% | 69.30% | 79.4% |
| AM-SSB | 92.1% | 95.0% | 0.05% | 0.0% |
| BPSK | 49.3% | 56.3% | 58.30% | 92.6% |
| CPFSK | 50.3% | 55.3% | 55.90% | 94.6% |
| GFSK | 52.5% | 61.7% | 60.12% | 96.9% |
| PAM4 | 62.8% | 65.3% | 67.85% | 94.7% |
| QAM16 | 34.6% | 42.3% | 68.17% | 60.6% |
| QAM64 | 45.1% | 49.5% | 75.48% | 64.1% |
| QPSK | 37.5% | 51.6% | 55.57% | 86.8% |
| WBFM | 34.1% | 35.6% | 68.40% | 49.2% |

![v2 confusion matrix, SNR ≥ 10 dB](figures/final_confusion_snr_ge10.png)

Main confusions at SNR ≥ 10 dB (test set):

| Mistake | v1 | v2 |
| --- | --- | --- |
| 8PSK called QPSK | 24.3% | 1.4% |
| QPSK called 8PSK | 14.8% | 1.1% |
| QAM16 called QAM64 | 34.1% | 23.9% |
| QAM64 called QAM16 | 34.8% | 28.1% |
| WBFM called AM-DSB | 43.0% | 41.2% |
| AM-DSB called WBFM | 10.5% | 14.0% (worse) |

</details>

<details>
<summary><b>Which features helped?</b></summary>

The v1 random forest, 5-fold CV on a 20,000-row sample of the training data:

| Features | Count | CV accuracy | Std | Accuracy at SNR ≥ 10 dB |
| --- | --- | --- | --- | --- |
| v1 | 12 | 0.475 | 0.003 | 0.795 |
| v1 + cumulants | 16 | 0.513 | 0.004 | 0.842 |
| v1 + spectral peaks | 15 | 0.508 | 0.003 | 0.836 |
| v1 + signal shape | 25 | 0.503 | 0.003 | 0.819 |
| all | 32 | 0.546 | 0.005 | 0.866 |

Every group helped, and together they helped most. Mutual information and forest
importance broadly agree on the ranking (Spearman correlation 0.75), but not on the
top spot: C42 is first by mutual information and |E[z⁴]| is first in the forest.
Forest importance is shared between similar features, so exact ranks mean little.

</details>

<details>
<summary><b>Which model?</b></summary>

Same sample and folds, all 32 features. Times are for fitting 16,000 rows and
predicting 4,000 on one PC with 22 logical cores.

| Model | CV accuracy | Std | Log loss | Fit (s) | Predict (s) |
| --- | --- | --- | --- | --- | --- |
| Random forest | 0.547 | 0.004 | 1.26 | 3.64 | 0.144 |
| RBF SVM | 0.546 | 0.006 |  | 7.95 | 2.860 |
| HistGradientBoosting | 0.538 | 0.006 | 1.26 | 4.32 | 0.090 |
| Softmax regression (L2) | 0.522 | 0.005 | 1.33 | 2.17 | 0.003 |
| QDA | 0.512 | 0.007 | 5.95 | 0.51 | 0.010 |
| LDA | 0.503 | 0.005 | 1.67 | 0.26 | 0.005 |
| k-NN | 0.495 | 0.007 | 2.27 | 0.03 | 0.260 |
| Majority baseline | 0.091 | 0.000 | 32.77 | 0.02 | 0.003 |

The SVM has no probabilities, so its log loss is blank. The rule, set before seeing
results, was to take the simplest model within two fold standard deviations of the
best. The random forest was the most accurate, and only the SVM came that close. The
forest also gives the probabilities that the "uncertain" answer needs.

What didn't help: gradient boosting did not beat the forest, using PCA to drop
components never beat keeping them all, and trying larger `C` values for the SVM and
softmax regression gave no real gain (`figures/model_grid_edge_check.csv`).

</details>

<details>
<summary><b>Knowing when it doesn't know</b></summary>

The model measures its own doubt as entropy in bits, from 0 (certain) to 3.46 (all 11
classes equally likely). Above **2.72 bits** the answer is marked "uncertain". That is
the largest limit where answered validation signals were at least 80% correct (80.1%).
On the test set the figure was 79.3%, just under the target.

![Accuracy against share of signals answered](figures/coverage_curve.png)

- **Calibration:** the model is somewhat underconfident. For example, answers given
  about 75% confidence were right 87% of the time (validation).
- **Catch:** it almost never answers AM-SSB with confidence (0.05% of test signals).
  AM-SSB looks like noise to these features, and noisy signals mostly get called
  AM-SSB. At SNR ≥ 10 dB, 95% of the "uncertain" test signals are AM-SSB.
- **WBFM called AM-DSB:** all 147 of these validation errors at SNR ≥ 10 dB were nearly
  constant tones. With silent audio, the two look the same.
- **Class tree:** a Ward's dendrogram of the class averages pairs QAM16/QAM64,
  AM-DSB/WBFM and 8PSK/QPSK first. The first two are also the most confused pairs.

![Ward's dendrogram of class averages](figures/class_dendrogram.png)

</details>

<details>
<summary><b>Softmax regression from scratch</b></summary>

`src/softmax_scratch.py` uses only NumPy. With `C=0.01` it agrees with scikit-learn on
98.8% of predictions after 1,000 steps and 99.6% after 3,000. With the weaker penalty
`C=1`, agreement is only 92.8% after 3,000 steps, because gradient descent has not
fully converged.

</details>

<details>
<summary><b>Version 1: results</b></summary>

Cross-validated accuracy (5-fold CV on a 20,000-row stratified tuning sample):

| Model | Mean accuracy | Std | Best params |
| --- | --- | --- | --- |
| Random Forest | 0.476 | 0.004 | `max_depth=20, n_estimators=200` |
| Decision Tree | 0.442 | 0.006 | `max_depth=10` |
| k-NN | 0.418 | 0.003 | `n_neighbors=31` |
| Logistic Regression (L2) | 0.415 | 0.005 | `C=100` |
| Logistic Regression (L1, saga) | 0.415 | 0.004 | `C=100` |
| Baseline (most frequent) | 0.091 | 0.000 | - |

Random Forest was chosen and refit on the full training set. On the held-out test set:

Overall test accuracy: 50.0% (baseline 9.1%), rising to about 83% at SNR ≥ 12 dB.

The test score is higher than the CV score because the final model was trained on the full 176,000-row training set rather than the 20,000-row tuning sample.

![Accuracy vs. SNR](figures/v1/accuracy_vs_snr.png)

![Confusion matrix, all SNR](figures/v1/confusion_matrix_all_snr.png)

![Confusion matrix, SNR ≥ 10 dB](figures/v1/confusion_matrix_snr_ge10.png)

</details>

<details>
<summary><b>Version 1: what I learned</b></summary>

- **Check features before trusting them.** I computed 13 statistical features from
  each signal's amplitude, phase and instantaneous frequency, then found that
  `amplitude_mean` was identical for every signal (about 1/128) because RadioML
  normalizes each one. It carried no information, so I dropped it and kept 12.

- **Noise sets the limit, not the model.** The random forest reached 47.6% (±0.4%)
  in cross-validation and 50.0% on the test set, against a 9.1% baseline, but accuracy depended almost entirely on SNR:
  near guessing below -12 dB, rising to about 83% from 12 dB up. This matched what the
  constellation plots showed during exploration, where low-SNR signals were
  indistinguishable from noise.

- **Errors follow the physics.** At SNR ≥ 10 dB, the two biggest confusions were
  ones I'd seen coming: WBFM was labeled AM-DSB 43% of the time, matching the
  near-flat AM-DSB amplitude I found during feature extraction (silent audio
  makes both look like a steady tone), and QAM16 and QAM64 were swapped about
  a third of the time, matching how similar their constellations looked. At low
  SNR, the model labeled most noisy signals as AM-SSB, effectively using it as
  a "noise" class.

- **Variation matters more than averages.** The top features were the standard
  deviations of amplitude, frequency and phase, which matches how each signal
  family encodes information. I'd predicted the phase features would be weak
  because each signal starts at a random phase; that held for phase_mean and
  phase_skew (both near the bottom), but phase_std ranked third, since how much
  the phase jumps is informative even when the starting angle is random.

- **Only add complexity when it pays.** I prefer simpler models, so I checked
  whether the random forest's lead over the decision tree (44.2% ± 0.6%) was real.
  The 3.4-point gap was far larger than the fold-to-fold spread, so the extra
  complexity was justified.

- **Learning rate decides everything in gradient descent.** I implemented binary
  logistic regression from scratch (sigmoid, log-loss, gradients, gradient
  descent). A learning rate of 0.5 converged in about 50 iterations, 0.01 was
  still improving after 1,000, and 20 overshot and oscillated without converging.
  My model agreed with scikit-learn on 99.8% of predictions.

</details>

## Design decisions

- 80/20 train/test split stratified by modulation and SNR together, the same in v1 and
  v2; the test set was used twice in total, once per version
- 10% of the remaining data (17,600 signals) is a validation set. In v2 it was used
  only to choose the "uncertain" threshold and to study coverage, calibration and
  errors. It did not influence features, model choice, tuning or fitting
- Scaling inside scikit-learn pipelines so no information leaks between
  cross-validation folds
- Hyperparameters tuned with 5-fold cross-validation on a 20,000-row stratified
  sample for speed, then the final model refit on
  all the training rows (v2 leaves validation out)
- Code organized into reusable modules (`src/`) with notebooks for exploration
- Best model served through a FastAPI endpoint that reuses the same feature code
  as training

## Limitations

- The dataset (RadioML 2016.10A) is synthetically generated, not captured from real-world radios.
- The hand-made statistical features (amplitude, phase, frequency moments) are less accurate than a neural network trained directly on the raw I/Q samples would be.
- Hyperparameters were tuned on a 20,000-row sample, so the best settings on the full data could differ.

- The test set has now been used twice, and v2's ideas came partly from v1's test errors, so v2's score may be slightly optimistic. A third version should use fresh data.
- v1 was trained on all non-test rows, including the ones v2 holds out for validation. v2 therefore learned from 10% fewer rows.
- The features cannot separate AM-SSB from noise, so AM-SSB is nearly always marked "uncertain", even on clean signals.
- WBFM with silent audio looks the same as AM-DSB, and 128 samples are often too few to separate QAM16 from QAM64.
- Below about -10 dB the model is close to guessing, as v1 was.
- The bootstrap interval covers luck in which signals were tested, not in how the models were trained.

## Dataset credit

The dataset is not included in this repo

[RadioML 2016.10A](https://www.deepsig.ai/datasets) by DeepSig Inc., licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
