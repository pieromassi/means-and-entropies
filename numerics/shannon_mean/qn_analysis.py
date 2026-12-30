"""Evaluate the sharp tail exponent through its offset from one."""

import numpy as np
from scipy.special import wrightomega


def q_offset_from_log_n(log_n):
    """Return q_n - 1 for finite L = log(n), n >= 2.

    Accept scalar or array-like real input and preserve its shape.
    The formula also defines a continuous extension in L.
    """
    if np.iscomplexobj(log_n):
        raise ValueError("Expected finite real log(n) with n >= 2.")
    length = np.asarray(log_n, dtype=float)
    if np.any(~np.isfinite(length)) or np.any(length < np.log(2.0)):
        raise ValueError("Expected finite real log(n) with n >= 2.")

    correction = np.log1p(-np.exp(-length))
    w = wrightomega(length - 1.0 + correction)
    return (1.0 + np.log(w) - correction) / w


def q_from_log_n(log_n):
    """Return q_n for finite L = log(n), n >= 2."""
    return 1.0 + q_offset_from_log_n(log_n)
