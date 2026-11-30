#!/usr/bin/env python3
"""Calculates the F1 score for each class in a confusion matrix."""
import numpy as np

sensitivity = __import__('1-sensitivity').sensitivity
precision = __import__('2-precision').precision


def f1_score(confusion):
    """Calculate the F1 score for each class in a confusion matrix.

    Args:
        confusion (numpy.ndarray): shape (classes, classes), rows are the
            correct labels, columns are the predicted labels.

    Returns:
        numpy.ndarray: shape (classes,), F1 score for each class.
    """
    recall = sensitivity(confusion)
    prec = precision(confusion)

    return 2 * (prec * recall) / (prec + recall)
