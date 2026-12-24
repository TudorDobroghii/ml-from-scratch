from Neural import Dense, Activation, ReLU, Sigmoid, NLL, NLL_grad
import numpy as np

class MLP():

    def __init__(self, X, Y):
        self.weights = {}
        self.X = X
        self.Y = Y
        self.network = [Dense(X.shape[1], X.shape[1]), ReLU(), Dense(X.shape[1],X.shape[1]), ReLU(), Dense(X.shape[1], 1), Sigmoid()]
        self.average_errors = []

    def train(self) -> None:
        epochs = 100
        learning_rate = 0.01

        # training:
        for e in range(epochs):
            error = 0
            perm = np.random.permutation(len(self.X))
            for x, y in zip(self.X[perm], self.Y[perm]):

                output = x.reshape(-1,1)

                for layer in self.network:
                    output = layer.forward(output)

                error += NLL(y, output).item()
                grad = NLL_grad(y, output)

                for layer in reversed(self.network):
                    grad = layer.backward(grad, learning_rate)

            self.average_errors.append(error / len(self.X))

        final_weights = {}
        for i in range(len(self.network)):
            final_weights[i] = (self.network[i].weights, self.network[i].bias)

        self.weights = final_weights
