#!/usr/bin/env python3
"""Gradient descent with L2 regularization."""
import numpy as np


def l2_reg_gradient_descent(Y, weights, cache, alpha, lambtha, L):
    """Update weights and biases using gradient descent with L2.

    Args:
        Y (numpy.ndarray): one-hot labels, shape (classes, m).
        weights (dict): weights and biases of the network.
        cache (dict): outputs of each layer of the network.
        alpha (float): learning rate.
        lambtha (float): L2 regularization parameter.
        L (int): number of layers of the network.
    """
    m = Y.shape[1]

    # Backpropagation: output layer (softmax)
    dZ = cache['A' + str(L)] - Y

    for layer in range(L, 0, -1):
        A_prev = cache['A' + str(layer - 1)]
        W = weights['W' + str(layer)]

        # Gradients (with L2 on W, not on b)
        dW = (1 / m) * np.matmul(dZ, A_prev.T) + (lambtha / m) * W
        db = (1 / m) * np.sum(dZ, axis=1, keepdims=True)

        # Compute dZ for the previous layer (if not the first one)
        if layer > 1:
            dZ = np.matmul(W.T, dZ) * (1 - A_prev ** 2)

        # Update in place
        weights['W' + str(layer)] -= alpha * dW
        weights['b' + str(layer)] -= alpha * db
