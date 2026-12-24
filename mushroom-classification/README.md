# Logistic Regression with Adam, from Scratch

Binary logistic regression fit by maximum likelihood, using a hand-written
implementation of the **Adam** optimizer (Kingma & Ba, 2015). Only NumPy and
pandas are used: no scikit-learn, no autodiff.

The model classifies mushrooms as poisonous or edible using the
[Secondary Mushroom dataset](https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset).

## Results

| | |
|---|---|
| Observations / features | 61,069 / 110 (after one-hot encoding) |
| Train / test split | 80 / 20 (seed 42) |
| Adam iterations to convergence | 170,229 |
| Train accuracy | 86.1 % |
| Test accuracy | **86.5 %** |

Train and test accuracy are almost the same, so the model is not overfitting.
What remains is the bias of a linear decision boundary on this data.

## Method

**Preprocessing.** Numeric columns are kept as-is. Each categorical column with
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

## Usage

```bash
pip install -r ../requirements.txt
python run_v1.py                      # default: seed 42, 20% test split
python run_v1.py --seed 7 --test-frac 0.3
```

A full run takes about 1 to 2 minutes on a laptop CPU, because the mini-batch
gradient is a plain Python loop.

## Files

| File                          | Contents |
|-------------------------------|---|
| `main_v1.py`                  | Data loading, log-likelihood, mini-batch gradient, Adam, prediction, accuracy |
| `run_v1.py`                   | Train/test split, training, and evaluation script |
| `data/secondary_mushroom.csv` | Dataset (CC BY 4.0, Wagner, Heider & Hattab, 2021) |

## Data source

Wagner, D., Heider, D., & Hattab, G. (2021). *Secondary Mushroom* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5FP5Q. Licensed under CC BY 4.0.
