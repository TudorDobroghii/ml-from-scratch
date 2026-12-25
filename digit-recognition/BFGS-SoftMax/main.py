import numpy as np
import pandas as pd


def load_data(path: str) -> tuple:
    """This method reads the data and creates the two matrices specified in the assignment description"""

    data = pd.read_csv(path, sep=';') # read the data

    labels = data.iloc[:, 0].to_numpy()
    classes = sorted(set(labels))
    d = len(classes) #number of unique digits present in the data
    m = data.shape[0]

    Y = np.zeros((m,d)) #create an empty matrix of zeros
    for i in range(m):
        col = classes.index(labels[i])
        Y[i,col] = 1 #add a 1 at the place indicated by the label

    X = data.iloc[:,1:].to_numpy(dtype=float)
    x_min = X.min()
    x_max = X.max()

    X_scaled = (X - x_min) / (x_max - x_min)

    return (X_scaled, np.array(Y))


def image_data(X, i: int):
    """This function returns the i-th row of the X np.array, which is an array of the pixels of an image"""
    side = int(np.sqrt(X.shape[1]))
    return (1- X[i,:]).reshape(side,side)


def grad_llh(theta, X, Y):
    """This function computes the partial derivatives with respect to each parameter in the theta vector iteratively and returns a np.array of these partial derivatives"""

    gradient = []
    Q = compute_Q(theta, X, Y)
    m, p = X.shape
    d = Y.shape[1]


    for j in range(d-1):
        #compute grad at vj, append to gradient
        #compute grad at wj, append to gradient
        #do that d-1 times
        partial_v = []
        partial_w = []
        for i in range(m):
            x_i = X[i,:]
            v_j = theta[j * (p+1)]
            w_j = theta[j*(p+1) + 1 : (j+1) * (p+1)]
            q_ij = np.exp(v_j + w_j @ x_i) / Q[i]
            partial_v.append(Y[i,j] - q_ij)
            partial_w.append((Y[i,j] - q_ij) * x_i)

        gradient.append(sum(partial_v))
        gradient.extend(sum(partial_w))#this adds both new j-th terms to the graident vector

    return np.array(gradient)

def compute_Q(theta, X, Y):
    """This function computes and outputs the normalizing constant for each observation"""
    Q = []
    m, p = X.shape
    d = Y.shape[1]
    for i in range(m):
        x_i = X[i, :]
        Q_i = 1 + sum(np.exp(theta[j * (p+1)] + theta[j*(p+1) + 1: (j+1)*(p+1)] @ x_i) for j in range(d - 1))
        Q.append(Q_i)  # this loop computes all normalizing constants for all observations(rows) in X

    return Q


def bisection(grad, L, delta):
    """This function uses the bisection method to find a better step size for the BFGS algorithm programmed later"""

    U = L + delta #initialize the upper bound

    while grad(U) < 0:
        U = L + 2 * (U - L) #as long as we're getting better values, keep going

    while U - L > delta:
        M = (L + U) / 2 #get the middle value

        if grad(M) < 0:
            L = M  #change L to M if we are decreasing at M

        elif grad(M) > 0:
            U = M #change U to M if we are increasing at M

        else:
            L, U = M, M #this terminates

    return (L + U) / 2


def line_search_BFGS(grad, x0, H0, delta, epsilon):
    """This function represents the BFGS algorithm using the bisection method step size"""

    H_k = H0
    x_k = x0
    iters = [x_k]
    gradx_k = grad(x_k)

    while np.linalg.norm(gradx_k) > epsilon:

        p_k = (-1) * H_k @ gradx_k
        grad_phi = lambda alpha : grad(x_k + alpha*p_k) @ p_k
        alpha_k = bisection(grad_phi, 0.0, delta)

        x_kp1 = x_k - alpha_k * H_k @ gradx_k
        gradx_kp1 = grad(x_kp1)
        H_k = bfgs_update(H_k, gradx_kp1 - gradx_k, x_kp1 - x_k)
        x_k = x_kp1
        iters.append(x_k)
        gradx_k = gradx_kp1 #switch so that the new gradient is used in the next iteration

    return iters

def bfgs_update(H_prev, y_prev, s_prev):
    """This is a separate function that computes the new iteration of the BFGS inverse-hessian approximation"""

    I = np.identity(H_prev.shape[0])

    W = I - np.outer(s_prev, y_prev)/np.inner(y_prev, s_prev)
    V = I - np.outer(y_prev, s_prev)/np.inner(y_prev,s_prev)

    H_new = W @ H_prev @ V + np.outer(s_prev,s_prev)/np.inner(y_prev,s_prev)

    return H_new


def mlogit(X, Y):
    """This function minimizes the negative log-likelihood function and returns the estimated parameter vector"""
    m, p = X.shape
    d = Y.shape[1]
    rho = 1e-2 * m
    size = (d - 1) * (p + 1)
    epsilon = 0.1 * np.sqrt(m * size)
    delta = 1e-2
    I = np.identity(size)

    iters = line_search_BFGS(lambda theta: -grad_llh(theta, X, Y) + rho * theta, np.zeros(size), d/m * I, delta, epsilon)

    return iters[-1]

def mlogit_accuracy(theta, X, Y):
    """This function outputs the average number of correct predictions for the dataset X"""
    digits = Y.argmax(axis=1)

    return np.mean(predict(theta, X) == digits)


def predict(theta, X):
    """This is a dummy function that just outputs the digit predicted by the likelihoods"""
    m, p = X.shape
    T = theta.reshape(-1, p + 1)
    V, W = T[:, 0], T[:, 1:]

    scores = V + X @ W.T
    scores = np.column_stack((scores, np.zeros(m)))
    return scores.argmax(axis=1)

def train_test_split(X, Y, beta, seed):
    """This function randomly splits the data into a train set and a test set"""

    rng = np.random.Generator(np.random.PCG64(seed))
    m = X.shape[0]
    train_size = int(np.round(beta*m))
    m_train = rng.choice(m, size=train_size, replace=False)
    m_test = np.setdiff1d(np.arange(m), m_train)
    return X[m_train],Y[m_train], X[m_test],  Y[m_test]


def split_mlogit_accuracies(X,Y):
    """This function splits the data, computes theta_hat and uses it to make predictions, which we measure the accuracy of"""

    X_train, Y_train, X_test, Y_test = train_test_split(X, Y,0.7, 123456)
    theta_hat = mlogit(X_train, Y_train)

    return mlogit_accuracy(theta_hat, X_train, Y_train), mlogit_accuracy(theta_hat, X_test, Y_test)
