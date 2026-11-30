#!/usr/bin/env python3
"""Determines if gradient descent should be stopped early."""


def early_stopping(cost, opt_cost, threshold, patience, count):
    """Determine if gradient descent should stop early.

    Args:
        cost (float): current validation cost.
        opt_cost (float): lowest recorded validation cost.
        threshold (float): threshold used for early stopping.
        patience (int): patience count used for early stopping.
        count (int): how long the threshold has not been met.

    Returns:
        tuple: (should_stop (bool), updated_count (int)).
    """
    if opt_cost - cost >= threshold:
        count = 0
    else:
        count += 1

    return count >= patience, count
