import numpy as np

from Neural import Dense, ReLU, Sigmoid, NLL, NLL_grad


class MLP:

    def __init__(self, X, Y):
        self.X = X
        self.Y = Y
        p = X.shape[1]
        self.network = [Dense(p, p), ReLU(), Dense(p, p), ReLU(), Dense(p, 1), Sigmoid()]
        self.average_errors = []

    def forward(self, x):
        '''Passes one observation through all layers and returns P(y = 1 | x) as a (1, 1) array'''
        output = x.reshape(-1, 1)
        for layer in self.network:
            output = layer.forward(output)
        return output

    def train(self, epochs=100, learning_rate=0.01) -> None:
        '''Stochastic gradient descent, one observation per update, reshuffled every epoch'''
        for _ in range(epochs):
            error = 0
            perm = np.random.permutation(len(self.X))

            for x, y in zip(self.X[perm], self.Y[perm]):
                output = self.forward(x)
                error += NLL(y, output).item()

                grad = NLL_grad(y, output)
                for layer in reversed(self.network):
                    grad = layer.backward(grad, learning_rate)

            self.average_errors.append(error / len(self.X))

    def predict(self, X):
        '''Returns the predicted probability of class 1 for every row of X'''
        return np.array([self.forward(x).item() for x in X])
