#!/usr/bin/env python3
"""ResNet-50 architecture"""
from tensorflow import keras as K

identity_block = __import__('2-identity_block').identity_block
projection_block = __import__('3-projection_block').projection_block


def resnet50():
    """
    Builds the ResNet-50 architecture as described in
    Deep Residual Learning for Image Recognition (2015).

    Returns: the Keras model
    """
    he_normal = K.initializers.HeNormal(seed=0)

    # Input
    X = K.Input(shape=(224, 224, 3))

    # Stage 1: conv1 (7x7, 64, stride 2) + BN + ReLU + max pool (3x3, stride 2)
    X = K.layers.Conv2D(64, (7, 7), strides=(2, 2), padding='same',
                        kernel_initializer=he_normal)(X)
    X = K.layers.BatchNormalization(axis=3)(X)
    X = K.layers.Activation('relu')(X)
    X = K.layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(X)

    # Stage 2: conv2_x (56x56) -> 1 projection block + 2 identity blocks
    X = projection_block(X, [64, 64, 256], s=1)
    X = identity_block(X, [64, 64, 256])
    X = identity_block(X, [64, 64, 256])

    # Stage 3: conv3_x (28x28) -> 1 projection block + 3 identity blocks
    X = projection_block(X, [128, 128, 512])
    X = identity_block(X, [128, 128, 512])
    X = identity_block(X, [128, 128, 512])
    X = identity_block(X, [128, 128, 512])

    # Stage 4: conv4_x (14x14) -> 1 projection block + 5 identity blocks
    X = projection_block(X, [256, 256, 1024])
    X = identity_block(X, [256, 256, 1024])
    X = identity_block(X, [256, 256, 1024])
    X = identity_block(X, [256, 256, 1024])
    X = identity_block(X, [256, 256, 1024])
    X = identity_block(X, [256, 256, 1024])

    # Stage 5: conv5_x (7x7) -> 1 projection block + 2 identity blocks
    X = projection_block(X, [512, 512, 2048])
    X = identity_block(X, [512, 512, 2048])
    X = identity_block(X, [512, 512, 2048])

    # Average pooling + Dense
    X = K.layers.AveragePooling2D((7, 7), strides=(1, 1), padding='valid')(X)
    X = K.layers.Dense(1000, activation='softmax',
                       kernel_initializer=he_normal)(X)

    model = K.models.Model(inputs=X)
    return model
