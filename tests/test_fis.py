"""Anchor and interpolation rules of gmsa.methods.fis, against the paper's formulas (D17). Needs torch: run on the server."""
from gmsa.methods.fis import anchors, bracket, frame_fraction


def test_anchors_keep_ends_and_rotate():
    assert anchors(21, 3, 0) == [0, 3, 6, 9, 12, 15, 18, 20]
    assert anchors(21, 3, 1) == [0, 1, 4, 7, 10, 13, 16, 19, 20]
    assert anchors(21, 3, 2) == [0, 2, 5, 8, 11, 14, 17, 20]
    assert anchors(21, 1, 0) == list(range(21))
    assert set().union(*[anchors(21, 5, r) for r in range(5)]) == set(range(21))


def test_bracket_is_linear_and_exact_at_anchors():
    A = anchors(21, 3, 0)
    lo, hi, w = bracket(21, A)
    for f in range(21):
        a, b = A[lo[f]], A[hi[f]]
        assert a <= f <= b
        assert (a == b and w[f] == 0.0) or abs(a + w[f] * (b - a) - f) < 1e-9


def test_frame_fraction():
    assert abs(frame_fraction(21, 3, 37) - (13 * 8 + 12 * 9 + 12 * 8) / (37 * 21)) < 1e-9
    assert frame_fraction(21, 1, 37) == 1.0
