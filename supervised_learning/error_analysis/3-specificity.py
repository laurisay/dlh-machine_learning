#!/usr/bin/env python3
"""Calculates the specificity for each class in a confusion matrix."""
import numpy as np


def specificity(confusion):
    """Calculate the specificity for each class in a confusion matrix.

    Args:
        confusion (numpy.ndarray): shape (classes, classes), rows are the
            correct labels, columns are the predicted labels.

    Returns:
        numpy.ndarray: shape (classes,), specificity for each class.
    """
    # True positives: diagonal of the confusion matrix
    TP = np.diag(confusion)

    # Total observations
    total = np.sum(confusion)

    # False positives per class: sum of column i minus TP
    FP = np.sum(confusion, axis=0) - TP

    # False negatives per class: sum of row i minus TP
    FN = np.sum(confusion, axis=1) - TP

    # True negatives per class
    TN = total - TP - FP - FN

    # Specificity = TN / (TN + FP)
    return TN / (TN + FP)
