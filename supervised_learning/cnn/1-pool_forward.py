#!/usr/bin/env python3
"""Pooling forward propagation"""
import numpy as np


def pool_forward(A_prev, kernel_shape, stride=(1, 1), mode='max'):
    """
    Performs forward propagation over a pooling layer.

    A_prev: numpy.ndarray (m, h_prev, w_prev, c_prev) previous layer output
    kernel_shape: tuple (kh, kw) size of the pooling kernel
    stride: tuple (sh, sw) strides for the pooling
    mode: 'max' or 'avg'

    Returns: output of the pooling layer
    """
    m, h_prev, w_prev, c_prev = A_prev.shape
    kh, kw = kernel_shape
    sh, sw = stride

    h_out = (h_prev - kh) // sh + 1
    w_out = (w_prev - kw) // sw + 1

    A = np.zeros((m, h_out, w_out, c_prev))

    if mode == 'max':
        op = np.max
    else:
        op = np.mean

    for i in range(h_out):
        for j in range(w_out):
            patch = A_prev[:, i * sh:i * sh + kh, j * sw:j * sw + kw, :]
            A[:, i, j, :] = op(patch, axis=(1, 2))

    return A
