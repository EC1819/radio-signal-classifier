"""Softmax (multi-class logistic) regression using only NumPy."""
import numpy as np


def softmax(scores: np.ndarray) -> np.ndarray:
    """Turn each row of scores into probabilities that sum to 1."""
    # Subtracting the largest score keeps exp() from overflowing.
    # It does not change the answer because it cancels in the division.
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


class ScratchSoftmaxRegression:
    """Softmax regression trained with full-batch gradient descent.

    Weights start at zero and there is no randomness, so the same data
    always gives the same model.

    learning_rate : step size of each update
    n_iters       : number of updates
    l2            : penalty strength; adds (l2 / 2) * sum(W ** 2) to the loss.
                    The bias is not penalized.
    """

    def __init__(self, learning_rate: float = 0.1, n_iters: int = 1000, l2: float = 0.0):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_iters < 1:
            raise ValueError("n_iters must be at least 1")
        if l2 < 0:
            raise ValueError("l2 cannot be negative")
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.l2 = l2
        self.classes_ = None
        self.W = None
        self.b = None
        self.losses = []

    def loss_and_gradients(
        self, X: np.ndarray, Y: np.ndarray, W: np.ndarray, b: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Cross-entropy loss and its gradients. Y is one-hot (one 1 per row)."""
        n_samples = X.shape[0]
        P = softmax(X @ W + b)

        true_class_probability = np.sum(P * Y, axis=1)
        cross_entropy = -np.mean(np.log(np.clip(true_class_probability, 1e-12, 1.0)))
        loss = cross_entropy + (self.l2 / 2) * np.sum(W**2)

        error = P - Y
        dW = X.T @ error / n_samples + self.l2 * W
        db = error.mean(axis=0)
        return float(loss), dW, db

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScratchSoftmaxRegression":
        """Learn the weights with gradient descent."""
        X = self._check_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1-D with one label per row of X")
        self.classes_, class_numbers = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("y must contain at least 2 classes")

        Y = np.eye(n_classes)[class_numbers]  # one-hot labels
        self.W = np.zeros((X.shape[1], n_classes))
        self.b = np.zeros(n_classes)
        self.losses = []

        for _ in range(self.n_iters):
            loss, dW, db = self.loss_and_gradients(X, Y, self.W, self.b)
            self.losses.append(loss)
            self.W -= self.learning_rate * dW
            self.b -= self.learning_rate * db
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of each class, in the order of classes_."""
        if self.W is None:
            raise ValueError("call fit before predicting")
        X = self._check_X(X)
        if X.shape[1] != self.W.shape[0]:
            raise ValueError(f"expected {self.W.shape[0]} features, got {X.shape[1]}")
        return softmax(X @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """The most likely class for each row."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2-D array")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values")
        return X
