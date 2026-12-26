#MNIST PYTORCH DATALOADER
import torch


class MyTransform:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean()
        std = x.std().clamp(min=0.1)

        x = (x - mean) / std

        return x
#PCA SVD
#deep ml problem 19
import numpy as np


def pca(data, k):
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)

    std = np.where(std == 0, 1, std)
    data_standardized = (data - mean) / std

    covariance = np.atleast_2d(np.cov(data_standardized, rowvar=False))

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    indices = np.argsort(eigenvalues)[::-1]
    components = eigenvectors[:, indices[:k]]

    for i in range(k):
        for value in components[:, i]:
            if abs(value) > 1e-10:
                if value < 0:
                    components[:, i] = -components[:, i]
                break

    return np.round(components, 4)

#deep ml problem 28
import numpy as np


def svd_2x2(A):
    A = np.asarray(A, dtype=float)

    eigenvalues, eigenvectors = np.linalg.eigh(A.T @ A)

    indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, indices]

    v1 = eigenvectors[:, 0]
    v2 = eigenvectors[:, 1]

    Av1 = A @ v1
    s1 = np.linalg.norm(Av1)

    if s1 == 0:
        return np.eye(2), np.zeros(2), eigenvectors.T

    u1 = Av1 / s1
    u2 = np.array([-u1[1], u1[0]])

    projection = u2 @ (A @ v2)

    if projection < 0:
        u2 = -u2
        projection = -projection

    U = np.column_stack((u1, u2))
    s = np.array([s1, projection])
    V = eigenvectors.T

    return U, s, V


#FOWARD AND BACK PROPOGATION EXERCISES
#BATCH NORM
import torch


def batchnorm2d(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)

    x_normalized = (x - mean) / torch.sqrt(var + eps)

    gamma = gamma.reshape(1, -1, 1, 1)
    beta = beta.reshape(1, -1, 1, 1)

    output = gamma * x_normalized + beta

    return output

import numpy as np


def bn_backward(X, gamma, dY, eps=1e-5):
    m = X.shape[0]

    mean = np.mean(X, axis=0)
    var = np.var(X, axis=0)

    X_normalized = (X - mean) / np.sqrt(var + eps)

    dgamma = np.sum(dY * X_normalized, axis=0)
    dbeta = np.sum(dY, axis=0)

    dX = (gamma / (m * np.sqrt(var + eps))) * (
        m * dY
        - np.sum(dY, axis=0)
        - X_normalized * np.sum(dY * X_normalized, axis=0)
    )

    return dX, dgamma, dbeta


# LAYER NORM
import torch


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)

    x_normalized = (x - mean) / torch.sqrt(var + eps)

    output = gamma * x_normalized + beta

    return output

#DROPOUT
import numpy as np


class DropoutLayer:
    def __init__(self, p):
        if not 0 <= p < 1:
            raise ValueError("p must be between 0 and 1")

        self.p = p
        self.mask = None

    def forward(self, x, training=True):
        if not training:
            return x

        self.mask = np.random.binomial(1, 1 - self.p, x.shape)

        return x * self.mask / (1 - self.p)

    def backward(self, grad):
        if self.mask is None:
            raise ValueError("No mask has been generated")

        return grad * self.mask / (1 - self.p)

#PReLU forward-Backward

import numpy as np


def prelu_forward(x, alpha=0.25):
    output = np.where(x > 0, x, alpha * x)

    return output


def prelu_backward(x, alpha, grad_output):
    grad_x = grad_output * np.where(x > 0, 1, alpha)

    grad_alpha = np.sum(grad_output * np.where(x <= 0, x, 0))

    return grad_x, grad_alpha


#optimizations
#sgd
import torch


def sgd_step(w, grad, lr):
    w_new = w - lr * grad

    return w_new
#sgd momentum
import torch


def momentum_step(w, grad, v, lr, mu):
    v_new = mu * v + grad
    w_new = w - lr * v_new

    return w_new, v_new
#rmsprop
import math


def rmsprop_update(params, grads, cache, lr=0.01, beta=0.9, epsilon=1e-8):
    updated_params = []
    updated_cache = []

    for i in range(len(params)):
        new_cache = beta * cache[i] + (1 - beta) * grads[i] ** 2

        new_param = params[i] - lr * grads[i] / (
            math.sqrt(new_cache) + epsilon
        )

        updated_params.append(new_param)
        updated_cache.append(new_cache)

    return updated_params, updated_cache
#adam
import numpy as np


def adam_optimizer(
    parameter, grad, m, v, t,
    learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8
):
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad ** 2

    m_corrected = m / (1 - beta1 ** t)
    v_corrected = v / (1 - beta2 ** t)

    parameter = parameter - learning_rate * m_corrected / (
        np.sqrt(v_corrected) + epsilon
    )

    return np.round(parameter, 5), np.round(m, 5), np.round(v, 5)
#muon
import numpy as np


def newtonschulz5(G, steps=5, eps=1e-7):
    transposed = G.shape[0] > G.shape[1]

    if transposed:
        G = G.T

    X = G / (np.linalg.norm(G, ord="fro") + eps)

    a = 3.4445
    b = -4.7750
    c = 2.0315

    for i in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X

    if transposed:
        X = X.T

    return X


def muon_update(theta, grad, B_prev, mu, lr):
    B_new = mu * B_prev + grad

    O = newtonschulz5(B_new)

    theta_new = theta - lr * O

    return theta_new, B_new, O

