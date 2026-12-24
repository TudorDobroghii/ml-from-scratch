"""Tests for main_v1.py. Run with `pytest test.py` or `python test.py`.

Uses small synthetic data, so it does not need handwriting.csv.
"""
import os
import tempfile

import numpy as np
import pandas as pd

import main as ml


# ---------- helpers (independent reference implementations) ----------

def make_data(m=40, p=3, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(m, p))
    labels = rng.integers(0, d, size=m)
    Y = np.zeros((m, d))
    Y[np.arange(m), labels] = 1
    theta = rng.normal(scale=0.3, size=(d - 1) * (p + 1))
    return X, Y, theta


def loglik(theta, X, Y):
    """Multinomial logit log-likelihood, last class = reference."""
    m, p = X.shape
    T = theta.reshape(-1, p + 1)
    scores = T[:, 0] + X @ T[:, 1:].T                    # (m, d-1)
    log_Q = np.log1p(np.exp(scores).sum(axis=1))         # (m,)
    return np.sum(Y[:, :-1] * scores) - np.sum(log_Q)


def numerical_grad(f, theta, h=1e-6):
    g = np.zeros_like(theta)
    for k in range(theta.size):
        e = np.zeros_like(theta)
        e[k] = h
        g[k] = (f(theta + e) - f(theta - e)) / (2 * h)
    return g


# ---------- load_data ----------

def write_csv(tmp, rows, n_pixels):
    path = os.path.join(tmp, "toy.csv")
    cols = ["digit"] + [f"p{k}" for k in range(n_pixels)]
    pd.DataFrame(rows, columns=cols).to_csv(path, sep=";", index=False)
    return path


def test_load_data_basic():
    rows = [[3, 0, 10, 20], [0, 5, 5, 15], [9, 1, 2, 40], [3, 7, 7, 7]]
    with tempfile.TemporaryDirectory() as tmp:
        X, Y = ml.load_data(write_csv(tmp, rows, 3))

    assert isinstance(X, np.ndarray) and isinstance(Y, np.ndarray)
    # all rows kept, same order, columns in file order
    assert X.shape == (4, 3)
    # one column per class present (0, 3, 9), sorted ascending
    assert Y.shape == (4, 3)
    assert np.all(Y.sum(axis=1) == 1)
    assert list(Y.argmax(axis=1)) == [1, 0, 2, 1]
    # affine map over the WHOLE matrix: global min -> 0, global max -> 1
    raw = np.array([r[1:] for r in rows], dtype=float)
    assert np.allclose(X, (raw - 0) / (40 - 0))
    assert X.min() == 0 and X.max() == 1


def test_load_data_labels_not_starting_at_zero():
    rows = [[10, 0, 1], [1, 2, 3], [5, 4, 5], [10, 6, 7]]
    with tempfile.TemporaryDirectory() as tmp:
        X, Y = ml.load_data(write_csv(tmp, rows, 2))
    assert Y.shape == (4, 3)                               # classes 1, 5, 10
    assert list(Y.argmax(axis=1)) == [2, 0, 1, 2]


def test_load_data_all_digits():
    rng = np.random.default_rng(5)
    labels = np.concatenate((np.arange(10), rng.integers(0, 10, size=20)))
    pixels = rng.integers(0, 256, size=(30, 16))
    rows = np.column_stack((labels, pixels)).tolist()
    with tempfile.TemporaryDirectory() as tmp:
        X, Y = ml.load_data(write_csv(tmp, rows, 16))
    assert Y.shape == (30, 10)
    assert np.array_equal(Y.argmax(axis=1), labels)        # here label == column
    assert np.isclose(X.min(), 0) and np.isclose(X.max(), 1)
    assert not np.isnan(X).any()


def test_image_data():
    for side in (28, 23, 5):
        X, _, _ = make_data(m=6, p=side * side)
        img = ml.image_data(X, 4)
        assert img.shape == (side, side)
        assert np.array_equal(img, X[4].reshape(side, side))


# ---------- likelihood pieces ----------

def test_compute_Q():
    X, Y, theta = make_data()
    p = X.shape[1]
    T = theta.reshape(-1, p + 1)
    expected = 1 + np.exp(T[:, 0] + X @ T[:, 1:].T).sum(axis=1)
    Q, M = ml.compute_Q(theta, X, Y)
    assert np.allclose(np.array(Q) * np.exp(M), expected)


def test_grad_llh_matches_finite_differences():
    X, Y, theta = make_data()
    analytic = ml.grad_llh(theta, X, Y)
    numeric = numerical_grad(lambda t: loglik(t, X, Y), theta)
    assert analytic.shape == theta.shape
    assert np.allclose(analytic, numeric, atol=1e-5)


def test_grad_llh_no_overflow():
    X, Y, theta = make_data()
    big_theta = theta * 1000                               # scores in the thousands: exp would overflow
    with np.errstate(over="raise", invalid="raise"):
        g = ml.grad_llh(big_theta, X, Y)
    assert np.all(np.isfinite(g))


# ---------- optimisation pieces ----------

def test_bisection_finds_root():
    delta = 1e-4
    alpha = ml.bisection(lambda a: a - 2.37, 0.0, delta)   # phi'(a) for phi = (a - 2.37)^2 / 2
    assert abs(alpha - 2.37) <= delta


def test_bfgs_update_secant_and_symmetry():
    rng = np.random.default_rng(1)
    n = 5
    H = np.eye(n)
    s = rng.normal(size=n)
    y = s + 0.1 * rng.normal(size=n)                       # keeps y's > 0
    H_new = ml.bfgs_update(H, y, s)
    assert np.allclose(H_new @ y, s)                       # secant condition
    assert np.allclose(H_new, H_new.T)


def test_line_search_BFGS_on_quadratic():
    rng = np.random.default_rng(2)
    n = 4
    M = rng.normal(size=(n, n))
    A = M @ M.T + n * np.eye(n)                            # positive definite
    b = rng.normal(size=n)
    grad = lambda x: A @ x - b                             # f(x) = x'Ax/2 - b'x
    iters = ml.line_search_BFGS(grad, np.zeros(n), np.eye(n), 1e-8, 1e-6)
    assert np.allclose(iters[-1], np.linalg.solve(A, b), atol=1e-4)


# ---------- prediction / evaluation ----------

def test_predict_matches_probability_rule():
    X, Y, theta = make_data()
    m, p = X.shape
    T = theta.reshape(-1, p + 1)
    Q = 1 + np.exp(T[:, 0] + X @ T[:, 1:].T).sum(axis=1)
    probs = np.column_stack((np.exp(T[:, 0] + X @ T[:, 1:].T) / Q[:, None], 1 / Q))
    assert np.allclose(probs.sum(axis=1), 1)
    assert np.array_equal(ml.predict(theta, X), probs.argmax(axis=1))


def test_mlogit_accuracy():
    X, Y, theta = make_data()
    preds = ml.predict(theta, X)
    Y_perfect = np.zeros_like(Y)
    Y_perfect[np.arange(len(preds)), preds] = 1
    assert ml.mlogit_accuracy(theta, X, Y_perfect) == 1.0


def check_split(X, Y, beta, seed, expected_train):
    m = len(X)
    X_tr, Y_tr, X_te, Y_te = ml.train_test_split(X, Y, beta, seed)
    assert len(X_tr) == len(Y_tr) == expected_train
    assert len(X_te) == len(Y_te) == m - expected_train
    # disjoint and together cover all rows
    assert len(np.unique(np.vstack((X_tr, X_te)), axis=0)) == m
    # rows of X and Y stay paired
    for Xs, Ys in ((X_tr, Y_tr), (X_te, Y_te)):
        for x, y in zip(Xs, Ys):
            i = np.where((X == x).all(axis=1))[0][0]
            assert np.array_equal(Y[i], y)
    # reproducible with the same seed
    assert np.array_equal(X_tr, ml.train_test_split(X, Y, beta, seed)[0])


def test_train_test_split():
    X, Y, _ = make_data(m=50)
    check_split(X, Y, 0.7, 123, 35)


def test_train_test_split_beta_as_array():
    X, Y, _ = make_data(m=50)
    check_split(X, Y, np.array(0.7), 123, 35)              # 0-d array
    check_split(X, Y, np.array([0.7]), 123, 35)            # 1-element array


def test_train_test_split_rounding():
    X, Y, _ = make_data(m=100)
    check_split(X, Y, 0.29, 1, 29)                         # 0.29*100 = 28.999... in floating point
    X, Y, _ = make_data(m=7)
    check_split(X, Y, 0.5, 1, 4)                           # np.round(3.5) = 4


# ---------- end to end ----------

def test_mlogit_learns_separable_data():
    rng = np.random.default_rng(3)
    d, p, per_class = 3, 2, 30
    centers = np.array([[4, 0], [-4, 0], [0, 4]])
    X = np.vstack([c + rng.normal(size=(per_class, p)) for c in centers])
    Y = np.repeat(np.eye(d), per_class, axis=0)
    theta_hat = ml.mlogit(X, Y)
    assert theta_hat.shape == ((d - 1) * (p + 1),)
    assert ml.mlogit_accuracy(theta_hat, X, Y) > 0.9


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")