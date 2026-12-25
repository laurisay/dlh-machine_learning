#!/usr/bin/env python3
"""PCA color augmentation"""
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

    n = tf.cast(tf.shape(flat)[0], tf.float32)
    cov = tf.matmul(centered, centered, transpose_a=True) / n

    eig_vals, eig_vecs = tf.linalg.eigh(cov)

    alphas_t = tf.cast(alphas, tf.float32)
    # delta = sum_i alpha_i * lambda_i * p_i
    delta = tf.linalg.matvec(eig_vecs, alphas_t * eig_vals)

    out = img + delta
    out = tf.clip_by_value(out, 0.0, 255.0)

    return tf.cast(out, tf.uint8)
