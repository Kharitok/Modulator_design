"""Optical FFT and edge-aware point-pattern diagnostics, lengths in um."""
from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from .geometry import validate_centers, bond_order


def rasterize(centers, geometry):
    """Binary phase amplitude at pixel centers: vacuum +1, solid -1.

    The returned image is an amplitude transfer function; its intensity
    transmission is identically one. Coordinates remain continuous in layout.
    """
    if np.ndim(centers) == 3:
        return np.stack([rasterize(p, geometry) for p in centers])
    validate_centers(centers, geometry)
    g = geometry
    ny, nx = g.shape
    t = np.full((ny, nx), -1, dtype=np.int8)
    r, dx = g.diameter_um / 2, g.pixel_um
    for x, y in centers:
        x0, x1 = max(0, int(np.floor((x-r)/dx))), min(nx, int(np.ceil((x+r)/dx)))
        y0, y1 = max(0, int(np.floor((y-r)/dx))), min(ny, int(np.ceil((y+r)/dx)))
        xx = (np.arange(x0, x1) + 0.5) * dx
        yy = (np.arange(y0, y1) + 0.5) * dx
        inside = (xx[None, :] - x)**2 + (yy[:, None] - y)**2 <= r*r
        patch = t[y0:y1, x0:x1]
        patch[inside] = 1
    return t


@lru_cache(maxsize=1)
def _jax_fft():
    import jax
    import jax.numpy as jnp
    from functools import partial

    @partial(jax.jit, static_argnames=("shape",))
    def calculate(t, shape):
        count = t.shape[-1] * t.shape[-2]
        normalization = jnp.sqrt(float(count * shape[-1] * shape[-2]))
        # Leading dimensions are independent designs, transformed in one batch.
        a = jnp.fft.fftshift(jnp.fft.fft2(t, s=shape, axes=(-2, -1)), axes=(-2, -1)) / normalization
        centered = t - t.mean(axis=(-2, -1), keepdims=True)
        b = jnp.fft.fftshift(jnp.fft.fft2(centered, s=shape, axes=(-2, -1)), axes=(-2, -1)) / normalization
        return a, jnp.abs(a)**2, jnp.abs(b)**2

    return calculate


def diffraction(transfer, pixel_um, pad_factor=1, backend="numpy"):
    """Power per DFT pixel, normalized to total incident power on the aperture.

    sum(power) = mean(|transfer|^2). With padding, sum remains unchanged,
    but individual central-pixel power is not the whole forward lobe.
    Frequencies are cycles/um, NOT radians/um. q = 2*pi*f if needed.
    """
    t = np.asarray(transfer, dtype=np.float64)
    if t.ndim not in (2, 3) or min(t.shape[-2:]) < 1 or not np.all(np.isfinite(t)):
        raise ValueError("transfer must be a finite image or batch of images")
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("pixel_um must be positive")
    if isinstance(pad_factor, bool) or int(pad_factor) != pad_factor or pad_factor < 1:
        raise ValueError("pad_factor must be a positive integer")
    shape = tuple(int(n * pad_factor) for n in t.shape[-2:])
    if backend == "jax":
        import jax
        # Analysis must retain precision even when reloading a saved mask in a
        # fresh process without first calling the random-start initializer.
        jax.config.update("jax_enable_x64", True)
        amplitude, power, fluctuation_power = (np.asarray(x) for x in _jax_fft()(t, shape=shape))
    elif backend == "numpy":
        denominator = np.sqrt(np.prod(t.shape[-2:]) * np.prod(shape))
        amplitude = np.fft.fftshift(np.fft.fft2(t, s=shape, axes=(-2, -1)), axes=(-2, -1)) / denominator
        power = np.abs(amplitude)**2
        centered = t - t.mean(axis=(-2, -1), keepdims=True)
        fluctuation_power = np.abs(np.fft.fftshift(np.fft.fft2(centered, s=shape, axes=(-2, -1)),
                                                 axes=(-2, -1)) / denominator)**2
    else:
        raise ValueError("backend must be numpy or jax")
    return {"amplitude": amplitude, "power": power,
            "fluctuation_power": fluctuation_power,
            "fx_per_um": np.fft.fftshift(np.fft.fftfreq(shape[1], d=pixel_um)),
            "fy_per_um": np.fft.fftshift(np.fft.fftfreq(shape[0], d=pixel_um)),
            "dc_power": power[..., shape[0]//2, shape[1]//2]}


def radial_average(image, fx, fy, edges):
    radius = np.hypot(np.asarray(fx)[None, :], np.asarray(fy)[:, None])
    weights = np.histogram(radius, bins=edges, weights=image)[0]
    counts = np.histogram(radius, bins=edges)[0]
    return np.divide(weights, counts, out=np.full(len(counts), np.nan), where=counts > 0)


def point_statistics(centers, geometry, bins=100):
    """Translation edge correction in the rectangle accessible to centers.

    The fixed-N normalization N(N-1) makes independent uniform centers the
    reference g=1, K=pi*r^2. Pair distances are continuous, not rasterized.
    """
    p = np.asarray(centers)
    n = len(p)
    span = geometry.center_span_um
    area = float(np.prod(span))
    edges = np.linspace(0, min(span) / 2, bins + 1)
    histogram = np.zeros(bins)
    if n > 1:
        pairs = cKDTree(p).query_pairs(edges[-1], output_type="ndarray")
        if len(pairs):
            delta = np.abs(p[pairs[:, 0]] - p[pairs[:, 1]])
            distances = np.hypot(delta[:, 0], delta[:, 1])
            overlap = (span[0] - delta[:, 0]) * (span[1] - delta[:, 1])
            weights = 2 * area**2 / (n * (n-1) * overlap)
            histogram = np.histogram(distances, bins=edges, weights=weights)[0]
        nearest = cKDTree(p).query(p, k=2)[0][:, 1]
    else:
        nearest = np.array([])
    annulus_area = np.pi * np.diff(edges**2)
    gr = histogram / annulus_area if n > 1 else np.full(bins, np.nan)
    return {"r_um": (edges[:-1] + edges[1:]) / 2, "r_edges_um": edges,
            "g_r": gr, "K_um2": np.cumsum(histogram),
            "L_minus_r_um": np.sqrt(np.cumsum(histogram)/np.pi) - edges[1:],
            "nearest_um": nearest, **bond_order(p)}


def structure_factor(centers, geometry, size=129, max_frequency=None, backend="numpy"):
    """Continuous centers, no disk form factor and no coordinate gridding.

    rho(f)=sum exp(-2*pi*i*f.r). Remove the known uniform finite-window mean
    N*w(f). Connected S=|rho-N*w|^2/N has independent-center expectation
    1-|w|^2. The additionally normalized image divides by that expectation
    except at DC, which is zero because N is fixed.
    """
    if size < 3 or size % 2 != 1:
        raise ValueError("structure-factor size must be odd and at least 3")
    max_frequency = max_frequency or 3 / geometry.separation_um
    f = np.linspace(-max_frequency, max_frequency, size)
    fx, fy = np.meshgrid(f, f)
    frequencies = np.column_stack((fx.ravel(), fy.ravel()))
    if backend == "jax":
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        @jax.jit
        def transform(q, p):
            return jnp.sum(jnp.exp(-2j * jnp.pi * (q @ p.T)), axis=1)
        rho = np.asarray(transform(frequencies, np.asarray(centers))).reshape(size, size)
    elif backend == "numpy":
        rho = np.concatenate([np.exp(-2j*np.pi*(q @ np.asarray(centers).T)).sum(axis=1)
                              for q in np.array_split(frequencies, max(1, len(frequencies)//2048))]).reshape(size, size)
    else:
        raise ValueError("backend must be numpy or jax")
    n = len(centers)
    span = geometry.center_span_um
    window = (np.sinc(fx * span[0]) * np.sinc(fy * span[1]) *
              np.exp(-2j * np.pi * (fx*geometry.width_um/2 + fy*geometry.height_um/2)))
    connected = np.abs(rho - n*window)**2 / n
    expectation = 1 - np.abs(window)**2
    normalized = np.divide(connected, expectation, out=np.zeros_like(connected), where=expectation > 1e-10)
    return {"frequency_per_um": f, "S_raw": np.abs(rho)**2/n,
            "S_connected": connected, "S_normalized": normalized}


def autocovariance(transfer, pixel_um, stride=2):
    """Linear, overlap-corrected covariance of mean-subtracted amplitude.

    Decimate for an economical diagnostic; no circular FFT wrap-around.
    Normalization is C(0)=1 unless variance vanishes. Large lags are noisy.
    """
    t = np.asarray(transfer, dtype=float)[::stride, ::stride]
    t = t - t.mean()
    ny, nx = t.shape
    total = fftconvolve(t, t[::-1, ::-1], mode="full")
    dy, dx = np.arange(-ny+1, ny), np.arange(-nx+1, nx)
    overlap = (ny - np.abs(dy[:, None])) * (nx - np.abs(dx[None, :]))
    cov = total / overlap
    origin = cov[ny-1, nx-1]
    cov = cov / origin if origin > 0 else np.zeros_like(cov)
    return {"covariance": cov, "dx_um": dx*pixel_um*stride, "dy_um": dy*pixel_um*stride}


def window_variance(centers, geometry, seed=0, windows=1000, reference_realizations=0):
    """Random square windows wholly inside center support; count variance/mean.

    This measures variance under window translation conditional on one pattern.
    Its reference differs from the joint pattern/window binomial variance.
    Calibrate with independent fixed-N patterns using this exact estimator.
    Overlapping test windows do not create independent pattern realizations.
    """
    if windows < 2 or int(windows) != windows:
        raise ValueError("windows must be an integer >= 2")
    if reference_realizations < 0 or int(reference_realizations) != reference_realizations:
        raise ValueError("reference_realizations must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    span = geometry.center_span_um
    first_side = min(max(geometry.separation_um, min(span)/40), min(span)*0.3)
    sides = np.geomspace(first_side, min(span)*0.6, 12)
    p = np.asarray(centers) - geometry.diameter_um/2
    tree = cKDTree(p)
    means, fano = [], []
    for side in sides:
        lo = rng.random((windows, 2)) * (span-side)
        counts = tree.query_ball_point(lo + side/2, r=side/2, p=np.inf, return_length=True)
        mean = float(counts.mean())
        means.append(mean)
        fano.append(float(counts.var(ddof=1)/mean) if mean > 0 else np.nan)
    result = {"window_side_um": sides, "mean_count": np.array(means), "fano_factor": np.array(fano)}
    if reference_realizations:
        ref_rng = np.random.default_rng(np.random.SeedSequence([seed, 47381]))
        refs = np.stack([window_variance(
            ref_rng.random((len(centers), 2))*span + geometry.diameter_um/2, geometry,
            seed=int(ref_rng.integers(0, 2**31-1)), windows=windows)["fano_factor"]
            for _ in range(reference_realizations)])
        # Empty windows in very sparse patterns can give undefined ratios.
        # Store the raw references too; never reinterpret missing values as zero.
        result.update(reference_fano_mean=np.nanmean(refs, axis=0),
                      reference_fano_low=np.nanquantile(refs, .1, axis=0),
                      reference_fano_high=np.nanquantile(refs, .9, axis=0),
                      reference_fano_realizations=refs)
    return result


def spectral_diagnostics(sf, geometry):
    """Descriptive narrow-peak and angular-order diagnostics, not a proof test.

    Use the center spectrum to avoid circular-hole form-factor zeros. A single
    random speckle maximum is expected; compare independent hard-core chains.
    """
    f = sf["frequency_per_um"]
    s = sf["S_normalized"]
    fx, fy = np.meshgrid(f, f)
    radius, theta = np.hypot(fx, fy), np.arctan2(fy, fx)
    edges = np.linspace(0, f[-1], 45)
    radial = radial_average(s, f, f, edges)
    bin_index = np.clip(np.digitize(radius, edges)-1, 0, len(radial)-1)
    expected = radial[bin_index]
    valid = ((radius > 2/min(geometry.center_span_um)) & (radius < f[-1]) &
             np.isfinite(expected) & (expected > 0.05))
    ratio = s[valid] / expected[valid]
    peak = float(ratio.max()) if len(ratio) else None
    # Angular power in the first neighbor shell: do not radial-average it away.
    shell = (radius > 0.7/geometry.separation_um) & (radius < 1.5/geometry.separation_um)
    weighted = s[shell]
    harmonics = {}
    for m in (2, 4, 6, 12):
        harmonics[f"angular_m{m}"] = float(abs(np.sum(weighted*np.exp(1j*m*theta[shell]))) /
                                            max(weighted.sum(), 1e-12))
    return {"max_peak_to_radial_mean": peak, **harmonics,
            "radial_frequency_per_um": (edges[:-1]+edges[1:])/2,
            "radial_S": radial}
