#!/usr/bin/env python3
"""PCA color augmentation"""
import numpy as np
import tensorflow as tf


def pca_color(image, alphas):
    """
    Performs PCA color augmentation as described in the AlexNet paper.

    image: 3D tf.Tensor containing the image to change
    alphas: tuple of 3 values, the amount each channel should change

    Returns: the augmented image
    """
    img = tf.cast(image, tf.float32)
    flat = tf.reshape(img, (-1, 3))
    mean = tf.reduce_mean(flat, axis=0)
    centered = flat - mean
    cov = tf.matmul(centered, centered, transpose_a=True) / tf.cast(
        tf.shape(flat)[0], tf.float32)
    eig_vals, eig_vecs = tf.linalg.eigh(cov)
    delta = tf.linalg.matvec(
        eig_vecs, tf.cast(alphas, tf.float32) * eig_vals)
    out = img + delta
    return tf.cast(tf.clip_by_value(out, 0, 255), tf.uint8)
