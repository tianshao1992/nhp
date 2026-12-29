"""Binary64 products for cancellation-sensitive sums."""


def _split(x):
    """Dekker split in binary64."""
    c = (2**27 + 1) * x
    high = c - (c - x)
    return high, x - high


def _product(u, v, *, left=None, right=None):
    """TwoProduct: the two parts sum to the exact product in the normal range."""
    p = u * v
    uh, ul = _split(u) if left is None else left
    vh, vl = _split(v) if right is None else right
    return p, ul * vl - (((p - uh * vh) - ul * vh) - uh * vl)
