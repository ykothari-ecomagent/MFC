#!/usr/bin/env python3
"""Interface curvature from a colour function on a uniform 2D grid: MFC's balanced-force estimate, training samples, and the
measures train.py and drop.py report.

The colour function c is 1 in the drop and 0 outside, smeared over about a cell as MFC initializes it (s_icpp_circle,
s_icpp_2d_modal): c = 1/2 - tanh(s (r - R(theta))/dx)/2 with s = smooth_coeff, R(theta) = R for a circle and
R (1 + eps cos(k theta + phase)) for a ripple. Curvature is kappa = -div(grad c/|grad c|): +1/R for a circular drop, -1/R for a
bubble (c = 1 outside). Fields are indexed [y, x] like MFC's restart files read by numpy.
"""

import numpy as np

CUTOFF = 1e-6  # MFC's capillary_cutoff (m_constants), on |grad c|
R_STENCIL = 4  # the network reads the 9x9 block of c around a cell: MFC's own estimate reaches 4 cells (2 smoothing passes,
# the normals' and their divergence's central differences), before its 3x3 weighted average


def _pad(a, w):
    return np.pad(a, w, mode="edge")


def _dx(a, h):
    """Central differences in x and y of a padded-by-1 field, returning the interior."""
    return (a[1:-1, 2:] - a[1:-1, :-2]) / (2 * h), (a[2:, 1:-1] - a[:-2, 1:-1]) / (2 * h)


def weighted_average(kraw, c, h, avg_rad=1):
    """MFC's average of a raw curvature over the (2 avg_rad + 1)^2 neighbourhood with |grad c| weights above CUTOFF
    (s_compute_csf_curvature, after the raw estimate, learned or not). Returns the curvature and the weights |grad c|."""
    w = np.hypot(*_dx(_pad(c.astype(np.float64), 1), h))
    w = np.where(w > CUTOFF, w, 0.0)
    pw, pk = _pad(w, avg_rad), _pad(kraw, avg_rad)
    ny, nx = c.shape
    num, den = np.zeros((ny, nx)), np.zeros((ny, nx))
    for dy in range(2 * avg_rad + 1):
        for dx in range(2 * avg_rad + 1):
            num += pw[dy : dy + ny, dx : dx + nx] * pk[dy : dy + ny, dx : dx + nx]
            den += pw[dy : dy + ny, dx : dx + nx]
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), w


def mfc_curvature(c, h, passes=2, avg_rad=1):
    """MFC's estimate on a Cartesian grid: kappa = -div(n), n = grad c~/|grad c~| from c~ = c after `passes` (1, 2, 1)/4 filter
    passes per direction (s_compute_csf_kappa_raw), then weighted_average. avg_rad = 0 gives the raw estimate."""
    cs = c.astype(np.float64)
    for _ in range(passes):
        p = _pad(cs, 1)
        col = p[:-2] + 2 * p[1:-1] + p[2:]
        cs = (col[:, :-2] + 2 * col[:, 1:-1] + col[:, 2:]) / 16.0
    g1, g2 = _dx(_pad(cs, 1), h)
    g = np.hypot(g1, g2)
    safe = np.where(g > CUTOFF, g, 1.0)
    n1, n2 = np.where(g > CUTOFF, g1 / safe, 0.0), np.where(g > CUTOFF, g2 / safe, 0.0)
    kraw = -(_dx(_pad(n1, 1), h)[0] + _dx(_pad(n2, 1), h)[1])
    return weighted_average(kraw, c, h, avg_rad)


def blocks(c, r=R_STENCIL):
    """The (2r+1)^2 block of c around every cell, edge-padded: (ny*nx, 2r+1, 2r+1), rows ordered y, x."""
    p = _pad(c, r)
    ny, nx = c.shape
    out = np.empty((ny, nx, 2 * r + 1, 2 * r + 1))
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out[:, :, dy, dx] = p[dy : dy + ny, dx : dx + nx]
    return out.reshape(ny * nx, 2 * r + 1, 2 * r + 1)


def learned(predict, r=R_STENCIL):
    """An estimate(c, h) from a model's predict(blocks) -> kappa h, followed by MFC's weighted average as in MFC."""
    return lambda c, h: weighted_average(np.asarray(predict(blocks(c, r))).reshape(c.shape) / h, c, h)[0]


def radius(theta, R, eps=0.0, k=0, phase=0.0):
    """R(theta) = R (1 + eps cos(k theta + phase)) and its first two derivatives in theta."""
    a = k * theta + phase
    return R * (1 + eps * np.cos(a)), -R * eps * k * np.sin(a), -R * eps * k * k * np.cos(a)


def curvature_of(theta, R, eps=0.0, k=0, phase=0.0):
    """Curvature of the curve r = R(theta) at theta, positive where it bends round the centre."""
    r, r1, r2 = radius(theta, R, eps, k, phase)
    return (r * r + 2 * r1 * r1 - r * r2) / (r * r + r1 * r1) ** 1.5


def drop(n, h, R, eps=0.0, k=0, phase=0.0, centre=(0.0, 0.0), s=0.95, bubble=False, extent=2.0):
    """MFC's smoothed colour function of a drop of radius R(theta) on the cell centres of [-extent, extent]^2, n cells per side."""
    xc = -extent + (np.arange(n) + 0.5) * h
    x, y = np.meshgrid(xc - centre[0], xc - centre[1])
    c = 0.5 - 0.5 * np.tanh(s * (np.hypot(x, y) - radius(np.arctan2(y, x), R, eps, k, phase)[0]) / h)
    return 1.0 - c if bubble else c


def samples(count, rng, r=R_STENCIL, radii=(2.0, 60.0), s_range=(0.5, 1.5), flat=0.05, rippled=0.5, amp=(0.02, 0.5), min_wavelength=4.0, max_variation=3.0, band=2.0, chunk=50_000):
    """`count` blocks of c around cells near an interface, with that interface's curvature times the cell width (kappa h).

    In cell units (h = 1): a drop or bubble of radius R (log-uniform in `radii`), smoothing s uniform in s_range. A fraction
    `rippled` has R(theta) = R (1 + eps cos(k theta + phase)), k from 2 up to a wavelength of `min_wavelength` cells, amplitude
    eps R log-uniform in `amp` cells and eps k^2 (the curvature's relative variation) at most `max_variation`; a fraction `flat`
    is straight (kappa = 0); the rest are circles. The block's centre cell lies within `band` cells of the interface, on a random
    ray, with a random sub-cell offset; the label is the interface's curvature where that ray crosses it, the same across the
    diffuse interface as the balanced-force model wants."""
    out, kap = [], []
    off = np.arange(-r, r + 1)
    X, Y = np.meshgrid(off, off)  # block cell centres relative to its centre cell
    for i0 in range(0, count, chunk):
        m = min(chunk, count - i0)
        R = np.exp(rng.uniform(*np.log(radii), m))
        kmax = np.maximum(2, np.floor(2 * np.pi * R / min_wavelength)).astype(int)
        ripple = rng.random(m) < rippled
        k = np.where(ripple, rng.integers(2, kmax + 1), 0)
        eps = np.where(ripple, np.minimum(np.exp(rng.uniform(*np.log(amp), m)) / R, max_variation / np.maximum(k, 1) ** 2), 0.0)
        phase = rng.uniform(0, 2 * np.pi, m)
        theta = rng.uniform(0, 2 * np.pi, m)
        d = rng.uniform(-band, band, m)
        s = rng.uniform(*s_range, m)
        bubble = rng.random(m) < 0.5
        straight = rng.random(m) < flat
        # Block centre: d cells out from the interface along the ray at theta, plus a sub-cell offset; label at its own angle
        rc = radius(theta, R, eps, k, phase)[0] + d
        cx, cy = rc * np.cos(theta) + rng.uniform(-0.5, 0.5, m), rc * np.sin(theta) + rng.uniform(-0.5, 0.5, m)
        bx, by = cx[:, None, None] + X, cy[:, None, None] + Y
        b = lambda a: a[:, None, None]  # noqa: E731
        dist = np.hypot(bx, by) - radius(np.arctan2(by, bx), b(R), b(eps), b(k), b(phase))[0]
        plane = (X * b(np.cos(theta)) + Y * b(np.sin(theta))) + b(d)
        c = 0.5 - 0.5 * np.tanh(b(s) * np.where(b(straight), plane, dist))
        out.append(np.where(b(bubble), 1.0 - c, c))
        kappa = np.where(straight, 0.0, curvature_of(np.arctan2(cy, cx), R, eps, k, phase))
        kap.append(np.where(bubble, -kappa, kappa))
    return np.concatenate(out), np.concatenate(kap)


def circle_errors(estimate, radii=(3, 5, 8, 13, 20, 40), s=0.95):
    """rms of kappa R - 1 over the interface cells (|grad c| above 5% of a one-cell jump) of whole drops, h = 1."""
    rows = []
    for R in radii:
        n = int(2 * R + 16)
        c = drop(n, 1.0, R, centre=(0.3, 0.2), s=s, extent=n / 2)
        band = weighted_average(np.zeros_like(c), c, 1.0)[1] > 0.05
        rows.append((R, int(band.sum()), np.sqrt(np.mean((estimate(c, 1.0)[band] * R - 1) ** 2))))
    return rows


def ripple_response(estimate, ks=(2, 4, 6, 8, 10, 12, 16), R=13.0, eps=0.01, s=0.95):
    """For drops r = R (1 + eps cos k theta), h = 1: the cos(k theta) part of the estimated curvature over the exact one's, over
    the interface cells. 1 is right; below 1 the ripple gets too little restoring force, below 0 a push the wrong way."""
    n = int(2 * R + 16)
    rows = []
    for k in ks:
        c = drop(n, 1.0, R, eps, k, centre=(0.23, 0.23), s=s, extent=n / 2)
        band = weighted_average(np.zeros_like(c), c, 1.0)[1] > 0.05
        xc = -n / 2 + np.arange(n) + 0.5
        th = np.arctan2(*np.meshgrid(xc - 0.23, xc - 0.23)[::-1])[band]
        cos = np.cos(k * th)
        amp = lambda f: np.sum(f * cos) / np.sum(cos * cos)  # noqa: E731
        rows.append((k, 2 * np.pi * R / k, amp(estimate(c, 1.0)[band]) / amp(curvature_of(th, R, eps, k))))
    return rows
