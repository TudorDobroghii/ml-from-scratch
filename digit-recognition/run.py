"""Fits the multinomial logit on handwriting.csv and reports train/test accuracy.

Put handwriting.csv in the same folder as this file and mlogit.py, then run:
    python run_mlogit.py
"""
import os
import time

import numpy as np

import main as ml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "handwriting.csv")


def main():
    t0 = time.perf_counter()
    X, Y = ml.load_data(DATA_PATH)
    m, p = X.shape
    d = Y.shape[1]
    print(f"Loaded {m} images with {p} pixels, {d} classes ({time.perf_counter() - t0:.1f}s)")
    print("Class counts:", Y.sum(axis=0).astype(int))

    X_train, X_test, Y_train, Y_test = ml.train_test_split(X, Y, 0.7, 123456)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")
    print(f"Parameters: {(d - 1) * (p + 1)}")

    t0 = time.perf_counter()
    theta_hat = ml.mlogit(X_train, Y_train)
    print(f"Fitted in {time.perf_counter() - t0:.1f}s")

    train_acc = ml.mlogit_accuracy(theta_hat, X_train, Y_train)
    test_acc = ml.mlogit_accuracy(theta_hat, X_test, Y_test)
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test accuracy:  {test_acc:.4f}")

    np.save(os.path.join(HERE, "theta_hat.npy"), theta_hat)
    print("Saved theta_hat.npy")


if __name__ == "__main__":
    main()
