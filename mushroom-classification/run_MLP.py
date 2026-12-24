import numpy as np

from Neural import load_data
from training import MLP


def predict(model, X):
    probs = []
    for x in X:
        output = x.reshape(-1, 1)
        for layer in model.network:
            output = layer.forward(output)
        probs.append(output.item())
    return np.array(probs)


def run(path, seed=42, train_frac=0.8, n_rows=None):
    np.random.seed(seed)  # makes the weight initialisation reproducible

    X, y = load_data(path, seed)  # already shuffled
    if n_rows is not None:
        X, y = X[:n_rows], y[:n_rows]

    split = int(train_frac * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # standardise using the training split only
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std == 0] = 1
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    model = MLP(X_train, y_train)
    model.train()

    train_acc = np.mean((predict(model, X_train) >= 0.5) == y_train)
    test_acc = np.mean((predict(model, X_test) >= 0.5) == y_test)

    print(f"Loss: {model.average_errors[0]:.4f} -> {model.average_errors[-1]:.4f}")
    print(f"Train accuracy: {train_acc:.3f}")
    print(f"Test accuracy:  {test_acc:.3f}")
    return model


if __name__ == "__main__":
    run("data/secondary_mushroom.csv")