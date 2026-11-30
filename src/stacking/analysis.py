import numpy as np
from numpy.typing import NDArray

from .estimator import Sums, delta_J

# rest-frame um; for picking line-free continuum bins near H-alpha
H_ALPHA = 0.65628
LINES = {
    "[OI]6300": 0.63003,
    "[OI]6364": 0.63637,
    "[NII]6548": 0.65480,
    "H-alpha": H_ALPHA,
    "[NII]6584": 0.65835,
    "[SII]6716": 0.67164,
    "[SII]6731": 0.67308,
}


def bin_groups(fine_edges: NDArray, coarse_edges: NDArray) -> NDArray:
    """Which coarse bin each fine bin falls in: (n_fine,) ints.

    Every coarse edge must be a fine edge.
    Fine bins outside the coarse range get -1 and `rebin` drops them."""
    assert np.isin(coarse_edges, fine_edges).all(), "coarse edges must be fine edges"

    # a fine bin belongs wherever its left edge does
    bins = np.searchsorted(coarse_edges, fine_edges[:-1], side="right") - 1
    bins[bins >= len(coarse_edges) - 1] = -1
    return bins


def one_hot(groups: NDArray, n_groups: int) -> NDArray:
    """(n_fine, n_groups) matrix, 1 where fine bin i is in group j; -1 rows are all 0."""
    return (groups[:, None] == np.arange(n_groups)[None, :]).astype(float)


def rebin(
    sums: Sums, r_groups: NDArray, n_r_groups: int, wl_groups: NDArray, n_wl_groups: int
) -> Sums:
    """Merge fine bins by adding S, Z, V, N; acts on the last two axes (r, wl), so
    any leading axes (region, label, slice, ...) come along unchanged.

    r_groups, wl_groups: from `bin_groups`."""
    assert sums.S.shape[-2:] == (len(r_groups), len(wl_groups))
    assert (r_groups < n_r_groups).all(), "found r_groups >= n_r_groups"
    assert (wl_groups < n_wl_groups).all(), "found wl_groups >= n_wl_groups"

    R, L = one_hot(r_groups, n_r_groups), one_hot(wl_groups, n_wl_groups)
    merge = lambda x: np.einsum("...ij,iI,jJ->...IJ", x, R, L)
    return Sums(*(merge(getattr(sums, k)) for k in "SZVN"))


def mix_slices(rand: Sums, ratio: NDArray) -> Sums:
    """Match randoms to each label's n(z) by weighting their z slices.

    rand:  (n_slice, n_r, n_wl)
    ratio: (n_label, n_slice), W_data / W_rand, i.e. how much each random slice counts
    out:   (n_label, n_r, n_wl); S, Z, N scale by ratio, V by ratio**2"""
    assert ratio.shape[1] == rand.S.shape[0]
    mix = lambda x, a: np.einsum("ls,s...->l...", a, x)
    return Sums(
        mix(rand.S, ratio),
        mix(rand.Z, ratio),
        mix(rand.V, ratio**2),
        mix(rand.N, ratio),
    )


def estimate(data: Sums, W_data: NDArray, rand: Sums, W_rand: NDArray) -> NDArray:
    """delta J for each label: (n_label, n_r, n_wl).

    data: (n_label, n_r, n_wl)   W_data: (n_label, n_slice)
    rand: (n_slice, n_r, n_wl)   W_rand: (n_slice,)

    = delta_J(data, mix_slices(rand, W_data / W_rand))"""
    empty = W_rand == 0
    assert not W_data[:, empty].any(), "data in a z slice with no randoms"
    ratio = np.divide(W_data, W_rand, out=np.zeros_like(W_data), where=~empty)
    return delta_J(data, mix_slices(rand, ratio))


def jackknife(data: Sums, W_data: NDArray, rand: Sums, W_rand: NDArray) -> NDArray:
    """`estimate` leaving out one region at a time: (n_region, n_label, n_r, n_wl).

    Same as `estimate`'s arguments, with a leading region axis on all four. Leaving
    region k out = total minus region k, for sums and weights alike."""
    n_region = len(W_rand)
    assert len(W_data) == data.S.shape[0] == rand.S.shape[0] == n_region

    def minus(s: Sums, k: int) -> Sums:
        return Sums(*(getattr(s, x).sum(0) - getattr(s, x)[k] for x in "SZVN"))

    tot_W_data, tot_W_rand = W_data.sum(0), W_rand.sum(0)
    return np.array([
        estimate(minus(data, k), tot_W_data - W_data[k], minus(rand, k), tot_W_rand - W_rand[k])
        for k in range(n_region)
    ])


def jackknife_cov(samples: NDArray) -> NDArray:
    """Covariance from jackknife samples.

    samples: (n_region, ...); the trailing axes are flattened
    out:     (n, n) with n = the product of the trailing axes"""
    n = len(samples)
    x = samples.reshape(n, -1)
    x = x - x.mean(axis=0)
    return (n - 1) / n * (x.T @ x)


def continuum_bins(wl_edges: NDArray) -> NDArray:
    """Indices of the bins that contain none of `LINES`."""
    has_line = np.zeros(len(wl_edges) - 1, dtype=bool)
    for wl in LINES.values():
        i = np.searchsorted(wl_edges, wl, side="right") - 1
        if 0 <= i < len(has_line):
            has_line[i] = True
    return np.flatnonzero(~has_line)


def line_excess(J: NDArray, wl_edges: NDArray) -> NDArray:
    """H-alpha bin minus continuum; acts on the last axis (wl), so J can be
    (n_label, n_r, n_wl) or (n_region, n_label, n_r, n_wl). Out: J's shape minus wl.

    The continuum is a straight line in ln(wl), fit by least squares to the line-free
    bins and evaluated at the H-alpha bin's centre. Bins are "line-free" if no line
    in `LINES` falls in them; with ~R=40 bins, the H-alpha bin also holds both [NII]
    lines, so this is really H-alpha + [NII]."""
    i_line = np.searchsorted(wl_edges, H_ALPHA, side="right") - 1
    assert 0 <= i_line < len(wl_edges) - 1, "H-alpha is outside wl_edges"
    cont = continuum_bins(wl_edges)
    assert len(cont) >= 2, "need two line-free bins for a sloped continuum"

    # the fit is linear in J, so it's a fixed weight per continuum bin
    x = np.log(np.sqrt(wl_edges[:-1] * wl_edges[1:]))  # log bin centres
    X = np.stack([np.ones(len(cont)), x[cont]], axis=1)
    weights = np.array([1, x[i_line]]) @ np.linalg.pinv(X)  # (len(cont),)

    return J[..., i_line] - J[..., cont] @ weights
