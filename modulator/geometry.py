"""Continuous geometry, random-start feasibility, and hard-core sampling.

JAX batches the dense all-pairs initialization. Numba executes sequential
Metropolis accept/reject moves with linked spatial cells on CPU. No lattice
initialization, simultaneous conflicting moves, or spectral-score selection.
"""
from dataclasses import dataclass, asdict
from functools import lru_cache
import math

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Geometry:
    width_um: float = 10.0
    height_um: float = 10.0
    diameter_um: float = 0.3
    separation_um: float = 0.45
    pixel_um: float = 0.01
    count: int | None = None
    fill_fraction: float | None = None

    def __post_init__(self):
        for name in ("width_um", "height_um", "diameter_um", "separation_um", "pixel_um"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if min(self.width_um, self.height_um) <= self.diameter_um:
            raise ValueError("Each extent must exceed the hole diameter")
        if self.separation_um < self.diameter_um:
            raise ValueError("Center separation must be at least the hole diameter")
        for length in (self.width_um, self.height_um):
            n = length / self.pixel_um
            if not np.isclose(n, round(n), rtol=0, atol=1e-7):
                raise ValueError("Each extent must be an integer multiple of pixel_um")
        if self.count is not None and self.fill_fraction is not None:
            raise ValueError("Specify count OR fill_fraction, not both")
        fraction = self.fill_fraction
        if self.count is None:
            fraction = 0.30 if fraction is None else fraction
            if not np.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError("fill_fraction must lie in (0, 1]")
            n = math.ceil(fraction * self.area_um2 / self.hole_area_um2 - 1e-12)
            object.__setattr__(self, "fill_fraction", fraction)
        else:
            n = self.count
            if isinstance(n, bool) or not np.isfinite(n) or n != int(n) or n < 1:
                raise ValueError("count must be a positive integer")
            n = int(n)
        object.__setattr__(self, "count", n)
        # Exclusion disks of radius separation/2 are disjoint and fit inside
        # this expanded rectangle. This bound is conservative, including walls.
        span = self.center_span_um
        upper = np.prod(span + self.separation_um) / (np.pi * (self.separation_um / 2)**2)
        if n > math.floor(upper + 1e-9):
            raise ValueError(f"count={n} exceeds conservative geometric upper bound {int(upper)}")

    @property
    def area_um2(self):
        return self.width_um * self.height_um

    @property
    def hole_area_um2(self):
        return np.pi * (self.diameter_um / 2)**2

    @property
    def actual_fill_fraction(self):
        return self.count * self.hole_area_um2 / self.area_um2

    @property
    def center_span_um(self):
        return np.array([self.width_um, self.height_um]) - self.diameter_um

    @property
    def shape(self):
        return (round(self.height_um / self.pixel_um), round(self.width_um / self.pixel_um))

    def to_dict(self):
        return {**asdict(self), "actual_fill_fraction": self.actual_fill_fraction,
                "area_um2": self.area_um2, "shape_yx": list(self.shape)}


class PackingError(RuntimeError):
    """Bounded random-start search did not find enough feasible configurations."""


def validate_centers(centers, geometry, tolerance_um=1e-10):
    p = np.asarray(centers, dtype=float)
    g = geometry
    if p.shape != (g.count, 2) or not np.all(np.isfinite(p)):
        raise ValueError(f"Expected finite centers with shape {(g.count, 2)}")
    lo = g.diameter_um / 2
    hi = np.array([g.width_um, g.height_um]) - lo
    if np.any(p < lo - tolerance_um) or np.any(p > hi + tolerance_um):
        raise ValueError("A hole extends beyond the aperture")
    minimum = float(cKDTree(p).query(p, k=2)[0][:, 1].min()) if len(p) > 1 else None
    if minimum is not None and minimum < g.separation_um - tolerance_um:
        raise ValueError(f"Minimum spacing {minimum:.12g} um is below {g.separation_um} um")
    return {"count": len(p), "minimum_center_distance_um": minimum,
            "minimum_edge_gap_um": None if minimum is None else minimum - g.diameter_um,
            "minimum_wall_clearance_um": float(np.minimum(p - lo, hi - p).min())}


@njit(cache=True)
def _overlap_energy_gradient(flat, count, target):
    p = flat.reshape(count, 2)
    grad = np.zeros_like(p)
    energy = 0.0
    for i in range(count):
        for j in range(i):
            dx, dy = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1]
            r2 = dx * dx + dy * dy
            if r2 < target * target:
                r = max(math.sqrt(r2), 1e-15)
                overlap = target - r
                energy += 0.5 * overlap * overlap
                factor = -overlap / r
                grad[i, 0] += factor * dx
                grad[i, 1] += factor * dy
                grad[j, 0] -= factor * dx
                grad[j, 1] -= factor * dy
    return energy, grad.ravel()


@lru_cache(maxsize=1)
def _jax_relaxer():
    import jax
    import jax.numpy as jnp
    from functools import partial
    jax.config.update("jax_enable_x64", True)

    @partial(jax.jit, static_argnames=("steps",))
    def relax(points, span, steps):
        n = points.shape[1]
        eye = jnp.eye(n)[None, :, :]
        m = jnp.zeros_like(points)
        v = jnp.zeros_like(points)

        def iteration(carry, iteration_index):
            p, m, v = carry
            # Gradually inflate exclusion distance from 0.65 to 1.00002.
            progress = iteration_index / jnp.maximum(steps - 1, 1)
            target = 0.65 + 0.35002 * jnp.minimum(progress / 0.65, 1.0)
            delta = p[:, :, None, :] - p[:, None, :, :]
            distance = jnp.sqrt(jnp.sum(delta**2, axis=-1) + eye)
            overlap = jnp.maximum(target - distance, 0) * (1 - eye)
            grad = -jnp.sum((overlap / jnp.maximum(distance, 1e-12))[..., None] * delta, axis=2)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            mhat = m / (1 - 0.9**(iteration_index + 1))
            vhat = v / (1 - 0.999**(iteration_index + 1))
            rate = 0.025 * (1 - progress) + 0.0003
            p = jnp.clip(p - rate * mhat / (jnp.sqrt(vhat) + 1e-10), 0, span)
            return (p, m, v), None

        (points, _, _), _ = jax.lax.scan(iteration, (points, m, v), jnp.arange(steps))
        return points

    return relax


def _initialize(g, rng, chains, attempts, steps, use_jax, log):
    scale = g.separation_um
    span = g.center_span_um / scale
    starts = rng.uniform(size=(attempts, g.count, 2)) * span
    if use_jax and steps:
        log(f"JAX relaxing {attempts} independent random starts, N={g.count}, {steps} steps")
        starts = np.array(_jax_relaxer()(starts, span, steps=steps))
    target = 1.00002  # Strict positive margin for all subsequent hard moves.
    bounds = [(0, float(span[axis])) for _ in range(g.count) for axis in range(2)]
    valid, residuals, optimizer_iterations = [], [], []
    for k, start in enumerate(starts):
        result = minimize(_overlap_energy_gradient, start.ravel(), args=(g.count, target),
                          jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 4500, "ftol": 1e-16,
                                   "gtol": 1e-10, "maxls": 40, "maxcor": 15})
        points = result.x.reshape(-1, 2) * scale + g.diameter_um / 2
        minimum = cKDTree(points).query(points, k=2)[0][:, 1].min() if g.count > 1 else scale
        residual = max(0., scale - minimum)
        residuals.append(float(residual))
        optimizer_iterations.append(int(result.nit))
        try:
            validate_centers(points, g)
            valid.append(points)
            log(f"  random start {k + 1}: valid ({len(valid)}/{chains})")
        except ValueError:
            log(f"  random start {k + 1}: remaining overlap {residual * 1000:.4g} nm")
        if len(valid) == chains:
            break
    if len(valid) < chains:
        raise PackingError(
            f"Found {len(valid)}/{chains} valid random starts after {attempts} attempts at "
            f"{g.actual_fill_fraction:.3%} coverage (N={g.count}); best remaining overlap "
            f"{min(residuals) * 1000:.6g} nm. This is a search failure, not a proof of "
            "infeasibility. Try more attempts/relaxation, lower density, or smaller spacing.")
    return np.array(valid), {"remaining_overlaps_um": residuals,
                             "polish_iterations": optimizer_iterations,
                             "initialization": "independent uniform random starts; soft overlap relaxation"}


@njit(cache=True)
def _metropolis(points, low, high, separation, step, sweeps, seed):
    """Random-scan reversible hard-core moves. Rebuild cells at each chunk."""
    np.random.seed(seed)
    n = len(points)
    nx = int((high[0] - low) / separation) + 1
    ny = int((high[1] - low) / separation) + 1
    head = np.full(nx * ny, -1, dtype=np.int64)
    following = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        cx = min(int((points[i, 0] - low) / separation), nx - 1)
        cy = min(int((points[i, 1] - low) / separation), ny - 1)
        cell = cy * nx + cx
        following[i], head[cell] = head[cell], i
    accepted = 0
    for _ in range(sweeps * n):
        i = np.random.randint(n)
        # Both proposal kernels are symmetric on the allowed center rectangle.
        if np.random.random() < 0.05:
            x = low + np.random.random() * (high[0] - low)
            y = low + np.random.random() * (high[1] - low)
        else:
            x = points[i, 0] + (2 * np.random.random() - 1) * step
            y = points[i, 1] + (2 * np.random.random() - 1) * step
        if x < low or y < low or x > high[0] or y > high[1]:
            continue
        cx = min(int((x - low) / separation), nx - 1)
        cy = min(int((y - low) / separation), ny - 1)
        ok = True
        for yy in range(max(0, cy - 1), min(ny, cy + 2)):
            for xx in range(max(0, cx - 1), min(nx, cx + 2)):
                j = head[yy * nx + xx]
                while j != -1:
                    if j != i:
                        dx, dy = points[j, 0] - x, points[j, 1] - y
                        if dx * dx + dy * dy < separation * separation:
                            ok = False
                            break
                    j = following[j]
                if not ok:
                    break
            if not ok:
                break
        if ok:
            oldcx = min(int((points[i, 0] - low) / separation), nx - 1)
            oldcy = min(int((points[i, 1] - low) / separation), ny - 1)
            oldcell, cell = oldcy * nx + oldcx, cy * nx + cx
            if oldcell != cell:
                j, previous = head[oldcell], -1
                while j != i:
                    previous, j = j, following[j]
                if previous == -1:
                    head[oldcell] = following[i]
                else:
                    following[previous] = following[i]
                following[i], head[cell] = head[cell], i
            points[i, 0], points[i, 1] = x, y
            accepted += 1
    return accepted / (sweeps * n)


def bond_order(centers):
    """Six-nearest-neighbor psi6; distinguish local order from global alignment."""
    n = len(centers)
    if n < 3:
        return {"psi6_global": 0., "psi6_local": 0.}
    idx = cKDTree(centers).query(centers, k=min(7, n))[1][:, 1:]
    delta = centers[idx] - centers[:, None, :]
    psi = np.mean(np.exp(6j * np.arctan2(delta[..., 1], delta[..., 0])), axis=1)
    return {"psi6_global": float(np.abs(psi.mean())), "psi6_local": float(np.abs(psi).mean())}


@dataclass
class DesignBatch:
    centers: np.ndarray
    snapshots: np.ndarray
    traces: list
    initialization: dict


def generate_designs(geometry, chains=3, seed=42, burn_sweeps=6000,
                     sample_sweeps=4000, snapshots=8, relax_steps=2500,
                     init_attempts=12, use_jax=True, log=lambda message: None):
    """Sample approximate maximum-entropy hard-core configurations.

    Finite runs do not certify equilibration. Inspect independent-chain traces
    and repeat with longer burn-in. `snapshots` are correlated within a chain.
    """
    for name, value in (("chains", chains), ("snapshots", snapshots),
                        ("sample_sweeps", sample_sweeps), ("init_attempts", init_attempts)):
        if value < 1 or int(value) != value:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("burn_sweeps", burn_sweeps), ("relax_steps", relax_steps)):
        if value < 0 or int(value) != value:
            raise ValueError(f"{name} must be a nonnegative integer")
    if sample_sweeps < snapshots:
        raise ValueError("sample_sweeps must be at least snapshots")
    rng = np.random.default_rng(seed)
    g = geometry
    initial, initialization = _initialize(g, rng, chains, max(init_attempts, chains),
                                          relax_steps, use_jax, log)
    final, all_snapshots, traces = [], [], []
    low = g.diameter_um / 2
    high = np.array([g.width_um, g.height_um]) - low
    for chain, initial_points in enumerate(initial):
        p = initial_points.copy()
        step = g.separation_um * 0.15
        trace = [{"sweep": 0, "phase": "initial", "acceptance": None,
                  "step_um": step, "msd_um2": 0., **bond_order(p)}]
        sweep = 0
        for start in range(0, burn_sweeps, 250):
            chunk = min(250, burn_sweeps - start)
            acceptance = _metropolis(p, low, high, g.separation_um, step, chunk,
                                     int(rng.integers(0, 2**31 - 1)))
            sweep += chunk
            trace.append({"sweep": sweep, "phase": "burn", "acceptance": acceptance,
                          "step_um": step, "msd_um2": float(np.mean(np.sum((p-initial_points)**2, axis=1))),
                          **bond_order(p)})
            step = float(np.clip(step * np.exp(1.5 * (acceptance - 0.30)),
                                 g.separation_um * 0.0001, g.separation_um * 2))
        chain_snapshots = []
        chunks = np.diff(np.r_[0, np.linspace(0, sample_sweeps, snapshots + 1, dtype=int)[1:]])
        for chunk in chunks:
            acceptance = _metropolis(p, low, high, g.separation_um, step, int(chunk),
                                     int(rng.integers(0, 2**31 - 1)))
            sweep += int(chunk)
            trace.append({"sweep": sweep, "phase": "sample", "acceptance": acceptance,
                          "step_um": step, "msd_um2": float(np.mean(np.sum((p-initial_points)**2, axis=1))),
                          **bond_order(p)})
            validate_centers(p, g)
            chain_snapshots.append(p.copy())
        final.append(p.copy())
        all_snapshots.append(chain_snapshots)
        traces.append(trace)
        log(f"chain {chain}: acceptance={acceptance:.3f}, {bond_order(p)}")
    return DesignBatch(np.array(final), np.array(all_snapshots), traces, initialization)
