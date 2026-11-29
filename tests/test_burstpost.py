"""What `iwildcam/burstpost.py` promises about its burst weights, on made-up frames.

    uv run --extra dev python -m pytest tests/test_burstpost.py -q
"""

from __future__ import annotations

import numpy as np

from iwildcam.burstpost import burst_mean, repeat_counts


def test_burst_mean_weights_and_fallback():
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    inv = np.array([0, 0, 1, 1])
    w = np.array([1.0, 3.0, 0.0, 0.0])          # burst 1 has no boxed frame
    q = burst_mean(p, inv, w)
    assert np.allclose(q[0], (0.25 * p[0] + 0.75 * p[1]))
    assert np.allclose(q[1], p[2] + p[3])       # plain sum, same argmax as the plain mean


def test_repeat_counts_same_box_counts_once():
    # burst 0: one box repeated in 3 frames + a different box; burst 1: a frame without a box
    xywh = np.array([[0.1, 0.1, 0.2, 0.2]] * 3 + [[0.6, 0.6, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2]])
    inv = np.array([0, 0, 0, 0, 1])
    box = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    n = repeat_counts(xywh, inv, box)
    assert n.tolist() == [3, 3, 3, 1, 1]
    w = box / n
    assert np.isclose(w[:3].sum(), 1.0) and w[3] == 1.0
