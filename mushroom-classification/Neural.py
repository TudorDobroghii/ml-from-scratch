import numpy as np
import pandas as pd


class Layer():

    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        #return output
        pass

    def backward(self, out_grad, learning_rate):
        #return gradient
        pass


class Dense(Layer):

    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(output_size, input_size) * np.sqrt(2 / input_size)
        self.bias = np.zeros((output_size, 1))

    def forward(self, input):
        self.input = input
        return self.weights @ input + self.bias

    def backward(self, out_grad, learning_rate):
        in_grad = self.weights.T @ out_grad
        weights_gradient = out_grad @ self.input.T
        self.weights -= learning_rate * weights_gradient
        self.bias -= learning_rate * out_grad
        return in_grad


class Activation(Layer):

    def __init__(self, activation, activation_grad):
        self.activation = activation
        self.weights = None
        self.bias = None
        self.activation_grad = activation_grad


    def forward(self, input):
        self.input = input
        return self.activation(self.input)

    def backward(self, out_grad, learning_rate):
        return out_grad * self.activation_grad(self.input)


class Sigmoid(Activation):

    def __init__(self):
        sigmoid = lambda x: sigmoid_func(x)
        sigmoid_grad = lambda x: sigmoid_grad_func(x)
        super().__init__(sigmoid, sigmoid_grad)



class ReLU(Activation):

    def __init__(self):
        relu = lambda x: np.maximum(0,x)
        relu_grad = lambda x: (x > 0).astype(float)
        super().__init__(relu, relu_grad)


def NLL(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y*np.log(p) + (1-y)*np.log(1-p))

def NLL_grad(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return (p-y)/(p*(1-p))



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

def sigmoid_func(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1, e) / (1 + e)

def sigmoid_grad_func(x):
    s = sigmoid_func(x)
    return s * (1 - s)