# v2 interview notes

## The concepts in plain language

**Normalization.** Every signal is scaled to the same average loudness before its
features are measured. A signal played 10 times louder then gets the same answer.

**I/Q as one complex number.** Each sample has two parts, I and Q. Writing them as
z = I + jQ gives an arrow with a length (amplitude) and an angle (phase).

**Moments and cumulants.** A moment is an average of a power of z. Squaring z doubles
its angle, so BPSK's two opposite points land on the same spot and the average is
large. Raising to the 4th power does the same for QPSK. Cumulants also subtract what
the lower powers already explain. On clean symbols |C40| is 2 for BPSK, 1 for QPSK and
0 for 8PSK. Real signals here are short, noisy and smoothed, so they don't hit those
values exactly.

**FFT peaks and frequency offset.** If the receiver is tuned slightly wrong, the
constellation slowly spins and a plain average cancels out. In an FFT the spin only
moves the peak sideways, so its height still shows the pattern.

**Spectrum shape.** The centroid is the spectrum's center, bandwidth is its spread, and
flatness says whether it looks like noise (flat) or a tone (one spike).

**Autocorrelation.** How similar a signal is to a delayed copy of itself. Smooth signals
stay similar for longer than noise does.

**Ablation.** Add one group of features at a time and see how much each helps. All 32
features scored 0.546 in CV, against 0.475 for the 12 v1 features.

**Mutual information.** How much knowing one feature tells you about the class. It looks
at each feature alone, while forest importance shows what the trees used together.

**Data leakage.** Letting information from the checking data slip into training. Scalers
and PCA sit inside pipelines so that each fold fits them on its own training part.

**Train, validation and test.** Training data fits the model. Validation data chose the
"uncertain" threshold and was used to study errors. Test data gave the final score.

**The models.** k-NN copies its nearest neighbors. Softmax regression and LDA draw
straight boundaries. QDA draws curved ones. An RBF SVM draws flexible ones. A random
forest averages many different trees. Gradient boosting builds trees one after another,
each fixing earlier mistakes.

**PCA.** Combines related features into fewer new ones. Dropping components did not
help any model here.

**Softmax regression.** Each class gets a score, and softmax turns the scores into
probabilities. Subtracting the largest score first stops the exponential from
overflowing. Before training all 11 classes are equally likely, so the loss is
ln(11) = 2.40.

**L2 penalty.** Discourages large weights. The bias is skipped because it only shifts the
scores. scikit-learn adds up the loss while my version averages it, so the matching
strength is 1 / (C × number of rows).

**Checking a gradient.** Nudge one weight up and down, see how the loss changes, and
compare that with the formula.

**Entropy.** One number for how unsure a prediction is: 0 bits means certain and 3.46
bits means all 11 classes look equally likely.

**Coverage.** The share of signals the model answers. On the test set v2 answered 57.6%
and got 79.3% of those right.

**Calibration.** Whether 75% confidence means right 75% of the time. This model is
underconfident: at about 75% it was right 87% of the time.

**Log loss.** Punishes confident wrong answers. QDA had fair accuracy (0.512) but a poor
log loss (5.95), so its probabilities can't be trusted.

**Ward's dendrogram.** Repeatedly joins the two groups whose merge adds the least spread.
QAM16 and QAM64 joined first.

**Paired bootstrap.** Redraw the test signals with replacement 10,000 times and score both
models on the same draw each time. The middle 95% of the differences was 5.92 to 6.61
points, so the gain is very unlikely to be luck in which signals were tested.

## Questions to answer yourself

1. Why is it a problem to look at the test set more than once, and how did you handle it?
2. Why does the 4th power of z help separate QPSK from 8PSK?
3. What goes wrong if you fit the scaler before splitting the data into folds?
4. Why did you choose the random forest when the SVM was almost as accurate?
5. Why must validation rows stay out of the final fit if they set the threshold?
6. Why does the model mark clean AM-SSB signals as uncertain?
7. Why does WBFM get mistaken for AM-DSB, and could a better model fix it?
8. Why do you subtract the largest score in softmax, and why doesn't it change the answer?
9. Why is the bootstrap paired, and what would change if it weren't?
10. If you built v3, what would you try first, and how would you test it fairly?
