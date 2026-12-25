#!/usr/bin/env python3
"""Identity block in ResNet"""
from tensorflow import keras as K


def identity_block(A_prev, filters):
    """
    Builds an identity block as described in
    Deep Residual Learning for Image Recognition (2015).

    A_prev: output from the previous layer
    filters: tuple/list (F11, F3, F12)

    Returns: activated output of the identity block
    """
    F11, F3, F12 = filters

    he_normal = K.initializers.HeNormal(seed=0)

    # First 1x1 convolution + BatchNorm + ReLU
    X = K.layers.Conv2D(F11, (1, 1), padding='same',
                        kernel_initializer=he_normal)(A_prev)
    X = K.layers.BatchNormalization(axis=3)(X)
    X = K.layers.Activation('relu')(X)

    # 3x3 convolution + BatchNorm + ReLU
    X = K.layers.Conv2D(F3, (3, 3), padding='same',
                        kernel_initializer=he_normal)(X)
    X = K.layers.BatchNormalization(axis=3)(X)
    X = K.layers.Activation('relu')(X)

    # Second 1x1 convolution + BatchNorm
    X = K.layers.Conv2D(F12, (1, 1), padding='same',
                        kernel_initializer=he_normal)(X)
    X = K.layers.BatchNormalization(axis=3)(X)

    # Add skip connection from the input
    X = K.layers.Add()([X, A_prev])

    # Final ReLU
    X = K.layers.Activation('relu')(X)

    return X
