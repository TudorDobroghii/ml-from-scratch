"""Train logistic regression with the from-scratch Adam optimizer and report accuracy.

Usage:
    python run_v1.py [--data data/secondary_mushroom.csv] [--seed 42] [--test-frac 0.2]
"""
import argparse
import time

import numpy as np

from dataset import load_data
from main_v1 import accuracy, adam, func_llh, logistic_prediction, mini_batch_grad_llh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/secondary_mushroom.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-frac", type=float, default=0.2)
    args = parser.parse_args()

    X, y = load_data(args.data, args.seed)  # already shuffled
    n_test = int(round(args.test_frac * len(y)))
    X_tr, y_tr = X[n_test:], y[n_test:]
    X_te, y_te = X[:n_test], y[:n_test]
    print(f"{X.shape[0]} observations, {X.shape[1]} features "
          f"({len(y_tr)} train / {len(y_te)} test)")

    t0 = time.perf_counter()
    iterates = adam(
        np.zeros(1 + X_tr.shape[1]),
        lambda th: -func_llh(th, X_tr, y_tr),
        lambda th, b: -mini_batch_grad_llh(th, X_tr, y_tr, b),
        X_tr.shape[0], 128, 0.001, 0.9, 0.999, 1e-8, 1e-8,
    )
    theta = iterates[-1]
    elapsed = time.perf_counter() - t0

    print(f"Adam stopped after {len(iterates) - 1} iterations in {elapsed:.1f}s")
    print(f"Final log-likelihood (train): {func_llh(theta, X_tr, y_tr):.2f}")
    print(f"Train accuracy: {accuracy(y_tr, logistic_prediction(X_tr, theta)):.4f}")
    print(f"Test accuracy:  {accuracy(y_te, logistic_prediction(X_te, theta)):.4f}")


if __name__ == "__main__":
    main()
