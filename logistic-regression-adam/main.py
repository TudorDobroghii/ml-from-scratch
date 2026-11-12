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

def sigmoid(X: np.ndarray, theta: np.ndarray) -> np.ndarray:

    t = theta[0] + X @ theta[1:]

    return 1 / ( 1 + np.exp(-t))


def func_llh(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    '''Computes the log likelihood'''

    t = theta[0] + X @ theta[1:]

    return np.sum(y * t - np.logaddexp(0, t))


def mini_batch_grad_llh(theta: np.ndarray, X: np.ndarray, y: np.ndarray, batch_bounds: tuple[int, int]) -> np.ndarray:
    '''Computes the mini-batch gradient of the likelihood function'''

    batch_size = batch_bounds[1] - batch_bounds[0]
    m = X.shape[0]
    summ = np.zeros(X.shape[1] + 1)

    for i in range(batch_bounds[0], batch_bounds[1]):

        summ += m * (y[i] - sigmoid(X[i], theta)) * np.concatenate(([1.0], X[i]))

    return summ / batch_size


def next_batch_bounds(batch_bounds: tuple[int, int], num_obs: int) -> tuple[int, int]:
    '''computes the next batch bounds using the conditions from the assignment description'''
    b_start, b_end = batch_bounds

    if 2*b_end - b_start < num_obs:
        return (b_end, 2*b_end - b_start)

    else:
        return (b_end - num_obs, 2*b_end - b_start - num_obs)


def adam(theta_0: np.ndarray, func, mini_batch_grad, num_obs: int, batch_size: int, alpha: float, beta1: float, beta2: float, epsilon: float, delta: float) -> list[np.ndarray]:
    '''This method represents the adam algorithm and return a list of all the iterates of the algorithm'''

    iterates: list[np.ndarray] = []
    iterates.append(theta_0)
    theta = theta_0
    m = 0
    v = 0
    b_start, b_end = (0, min(num_obs, batch_size))
    itr = 0
    val = np.inf

    while True:
        itr += 1
        g_k = mini_batch_grad(theta, (b_start, b_end)) #compute mini batch gradient
        m = beta1 * m + (1 - beta1) * g_k #first moment estimate m_k+1
        v = beta2 * v + (1-beta2) * (g_k ** 2) #second moment estimate v_k+1
        m_hat = m / (1- np.power(beta1, itr)) #correcting first moment bias
        v_hat = v / (1 - np.power(beta2, itr)) #correcting second moment bias
        theta = theta-  alpha * m_hat / (np.sqrt(v_hat) + epsilon) #computes the theta_k+1 using the descent step
        iterates.append(theta)

        new_b_start, new_b_end = next_batch_bounds((b_start, b_end), num_obs)
        if new_b_start < b_end:
            curr_val = func(theta) #getting the value of f(theta_k+1)
            if val - curr_val < delta: #terminate if the improvement is smaller than delta
                return iterates

            val = curr_val

        b_start, b_end = new_b_start, new_b_end #if the algo hasn't terminated, update the bounds for the next iteration


def logit(X: np.ndarray, y: np.ndarray) -> float:
    '''computes and returns the maximizer of the log likelihood function using the adam algorithm'''
    theta_0 = np.zeros(1+X.shape[1])

    iterates = adam(theta_0, lambda theta: -func_llh(theta, X, y), lambda theta, batch_bounds: -mini_batch_grad_llh(theta, X, y, batch_bounds), X.shape[0], 128, 0.001, 0.9, 0.999, 1e-8, 1e-8)

    return iterates[-1]


def logistic_prediction(X: np.ndarray, theta) -> np.ndarray:
    '''computes the vector of predictions using the maximizer found using the adam algorithm'''

    return (sigmoid(X, theta) >= 0.5).astype(int)


def accuracy(y, yhat) -> float:
    '''computes the percentage of correct predictions'''

    return np.mean(y == yhat)
