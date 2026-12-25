import numpy as np
import pandas as pd


def load_data(path: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    '''Applying algorithm 1 to the file respective to the path parameter to use for the model'''

    file = pd.read_csv(path, sep=';')
    X = []

    for c in file.columns:
        if c == 'class':
            continue

        if pd.api.types.is_numeric_dtype(file[c]):
            X.append(file[c])

        else:
            types = sorted(file[c].unique())
            for i in range(1, len(types)):
                v = types[i]
                X.append((file[c] == v).astype(float))

    rng = np.random.default_rng(seed=seed)
    y = (file['class'] == 'poisonous').to_numpy(dtype=float)
    perm = rng.permutation(len(y))

    X = np.column_stack(X)[perm]
    y = np.array(y)[perm]

    return (X, y)
