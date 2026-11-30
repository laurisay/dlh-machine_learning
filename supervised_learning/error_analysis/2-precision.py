#!/usr/bin/env python3
"""Calculates the precision for each class in a confusion matrix."""
import numpy as np


def precision(confusion):
    """Calculate the precision for each class in a confusion matrix.

    Args:
        confusion (numpy.ndarray): shape (classes, classes), rows are the
            correct labels, columns are the predicted labels.

    Returns:
        numpy.ndarray: shape (classes,), precision for each class.
    """
    # True positives: diagonal of the confusion matrix
    TP = np.diag(confusion)

    # Total predictions per class: sum over each column
    predicted_per_class = np.sum(confusion, axis=0)

    # Precision = TP / (TP + FP)
    return TP / predicted_per_class
