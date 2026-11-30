#!/usr/bin/env python3
"""Forward propagation with dropout."""
import numpy as np


def dropout_forward_prop(X, weights, L, keep_prob):
    """Conduct forward propagation using Dropout.

    Args:
        X (numpy.ndarray): input data, shape (nx, m).
        weights (dict): weights and biases of the network.
        L (int): number of layers in the network.
        keep_prob (float): probability that a node will be kept.

    Returns:
        dict: outputs of each layer and dropout masks.
    """
    cache = {'A0': X}

    for layer in range(1, L):
        W = weights['W' + str(layer)]
        b = weights['b' + str(layer)]
        A_prev = cache['A' + str(layer - 1)]

        # Linear + tanh activation
        Z = np.matmul(W, A_prev) + b
        A = np.tanh(Z)

        # Dropout mask
        D = (np.random.rand(*A.shape) < keep_prob).astype(int)

        # Inverted dropout: scale kept activations by 1/keep_prob
        A = A * D / keep_prob

        cache['A' + str(layer)] = A
        cache['D' + str(layer)] = D

    # Last layer: softmax (no dropout)
    W = weights['W' + str(L)]
    b = weights['b' + str(L)]
    A_prev = cache['A' + str(L - 1)]

    Z = np.matmul(W, A_prev) + b
    exp_Z = np.exp(Z)
    cache['A' + str(L)] = exp_Z / np.sum(exp_Z, axis=0, keepdims=True)

    return cache
