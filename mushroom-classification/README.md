# Mushroom Classification, from Scratch

Two binary classifiers written by hand, using only NumPy and pandas (no
scikit-learn, no autodiff):

1. **Logistic regression** fit by maximum likelihood, using a hand-written
   implementation of the **Adam** optimizer (Kingma & Ba, 2015).
2. **A multilayer perceptron (MLP)** with hand-written backpropagation, trained by
   stochastic gradient descent.

Both classify mushrooms as poisonous or edible using the
[Secondary Mushroom dataset](https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset).

## Results

61,069 observations and 110 features after one-hot encoding, split 80 / 20 (seed 42).
The two scripts take different rows as the test set.

| | Logistic regression | MLP |
|---|---|---|
| Training | 170,229 Adam iterations | 100 epochs of SGD |
| Train accuracy | 86.1 % | 100.0 % |
| Test accuracy | **86.5 %** | **100.0 %** |

For logistic regression, train and test accuracy are almost the same, so the model is
not overfitting. What remains is the bias of a linear decision boundary, which the
hidden layers of the MLP remove.

## Logistic regression

**Preprocessing (both models).** Numeric columns are kept as-is. Each categorical column with
*K* levels becomes *K − 1* dummy variables, with the first level in sorted order as
the reference category. Rows are shuffled with a seeded permutation.

**Model.** $P(y_i = 1 \mid x_i) = \sigma(\theta_0 + x_i^\top \theta_{1:})$, with log-likelihood

$$
\ell(\theta) = \sum_{i=1}^{n} \Big[ y_i\, t_i - \log\big(1 + e^{t_i}\big) \Big], \qquad t_i = \theta_0 + x_i^\top \theta_{1:},
$$

computed with `np.logaddexp(0, t)` for numerical stability.

**Mini-batch gradient.** For a batch $B$, the gradient estimate is

$$
\hat g(\theta) = \frac{n}{|B|} \sum_{i \in B} \big(y_i - \sigma(t_i)\big) \begin{pmatrix} 1 \\ x_i \end{pmatrix},
$$

which is an unbiased estimator of the full-sample gradient $\nabla \ell(\theta)$.
Batches walk through the data cyclically and wrap around at the end.

**Adam.** Maximizing $\ell$ is the same as minimizing $-\ell$, so the optimizer receives
the negated objective and gradient. Each step updates the bias-corrected first and
second moment estimates:

$$
m_k = \beta_1 m_{k-1} + (1-\beta_1) g_k, \quad
v_k = \beta_2 v_{k-1} + (1-\beta_2) g_k^2, \quad
\theta_k = \theta_{k-1} - \alpha \frac{m_k / (1-\beta_1^k)}{\sqrt{v_k / (1-\beta_2^k)} + \varepsilon}.
$$

**Stopping rule.** The objective is evaluated only at epoch boundaries, when the batch
window wraps around. The algorithm stops when the improvement since the last epoch
falls below $\delta$.

Hyperparameters: $\alpha = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$,
$\varepsilon = 10^{-8}$, $\delta = 10^{-8}$, batch size 128.

## Multilayer perceptron

**Architecture.** With $p = 110$ inputs:
Dense($p$, $p$) → ReLU → Dense($p$, $p$) → ReLU → Dense($p$, 1) → Sigmoid.
Features are standardised with the mean and standard deviation of the training split.

<p align="center">
  <img src="figures/mlp.svg" alt="MLP architecture: 110 inputs, two hidden layers of 110 ReLU units, one sigmoid output">
</p>

**Loss.** Negative Bernoulli log-likelihood (binary cross-entropy), for output $\hat p$:

$$
L = -\big[ y \log \hat p + (1-y) \log(1-\hat p) \big], \qquad
\frac{\partial L}{\partial \hat p} = \frac{\hat p - y}{\hat p (1-\hat p)}.
$$

**Backpropagation.** Each layer receives the gradient of the loss with respect to its
output and returns the gradient with respect to its input. For a dense layer
$z = Wx + b$ and an activation $a = f(z)$:

$$
\frac{\partial L}{\partial W} = \frac{\partial L}{\partial z} x^\top, \quad
\frac{\partial L}{\partial b} = \frac{\partial L}{\partial z}, \quad
\frac{\partial L}{\partial x} = W^\top \frac{\partial L}{\partial z}, \quad
\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \odot f'(z).
$$

**Training.** SGD with one observation per update, reshuffled every epoch, learning
rate 0.01. Weights use He initialisation (variance $2/n_{\text{in}}$), biases start at zero.

## Usage

```bash
pip install -r ../requirements.txt
python run_v1.py                      # default: seed 42, 20% test split
python run_v1.py --seed 7 --test-frac 0.3
python run_MLP.py                     # multilayer perceptron
```

Logistic regression takes about 1 to 2 minutes on a laptop CPU and the MLP roughly 10,
because the updates are plain Python loops.

## Files

| File | Contents |
|---|---|
| `dataset.py` | Data loading and one-hot encoding, shared by both models |
| `main_v1.py` | Logistic regression: log-likelihood, mini-batch gradient, Adam, prediction, accuracy |
| `run_v1.py` | Trains and evaluates the logistic regression |
| `Neural.py` | Dense, ReLU and Sigmoid layers, loss and its gradient |
| `training.py` | The `MLP` class: forward pass, SGD training loop, prediction |
| `run_MLP.py` | Trains and evaluates the MLP |
| `data/secondary_mushroom.csv` | Dataset (CC BY 4.0, Wagner, Heider & Hattab, 2021) |

## Data source

Wagner, D., Heider, D., & Hattab, G. (2021). *Secondary Mushroom* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5FP5Q. Licensed under CC BY 4.0.
