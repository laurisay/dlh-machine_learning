#!/usr/bin/env python3
"""Calculates the cost of a neural network with L2 regularization."""
import numpy as np


def l2_reg_cost(cost, lambtha, weights, L, m):
    """Calculate the cost of a neural network with L2 regularization.

    Args:
        cost (float): cost of the network without L2 regularization.
        lambtha (float): regularization parameter.
        weights (dict): weights and biases (numpy.ndarrays).
        L (int): number of layers in the neural network.
        m (int): number of data points used.

    Returns:
        float: cost of the network accounting for L2 regularization.
    """
    l2_cost = 0
    for layer in range(1, L + 1):
        W = weights['W' + str(layer)]
        l2_cost += np.sum(np.square(W))
    return cost + (lambtha / (2 * m)) * l2_cost
