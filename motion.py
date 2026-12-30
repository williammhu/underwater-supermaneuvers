"""Causal robust common translation for a pair of fixed targets."""

from dataclasses import replace, dataclass
import numpy as np


def solve(m, t, history, horizon=2.0, ridge=0.4, scale=0.035):
    """Fit independent intercepts + shared velocity and acceleration bias.
    D and I are causal prefix integrals in gyro-stabilized IMU axes.
    All anchors come from real stereo measurements, never predicted readouts.
    """
    i = m.idx[t]
    if not m.ok[i] or m.time[i] < 0.25:
        return None
    obs = [
        (k, a)
        for k, group in enumerate(history)
        for a in group
        if 0 <= t - a.stamp <= horizon * 1e9
        and m.segment[i] == m.segment[m.idx[a.stamp]]
    ]
    times = np.array([a.stamp for _, a in obs], dtype=np.int64)
    if len(set(times)) < 3 or times.max() != t or t - times.min() < 400_000_000:
        return None
    ids = np.array([m.idx[u] for u in times])
    dt = (times - t)[:, None] * 1e-9
    tags = np.array([k for k, a in obs])
    cols = np.unique(tags)
    norm = np.linalg.norm(m.I[i])
    if norm < 1e-8:
        return None
    g = 9.80665 * m.I[i] / norm
    z = (
        np.stack([a.y for _, a in obs])
        + m.D[ids]
        - m.D[i]
        - dt * m.I[i]
        - 0.5 * dt**2 * g
    )
    X = np.column_stack([tags[:, None] == cols, dt, 0.5 * dt**2])
    # Reweight whole 3D measurements, never individual coordinates.
    penalty = np.diag([0.0] * len(cols) + [1e-5, ridge**2])
    w = np.ones(len(obs))
    for _ in range(6):
        wx = X.T * w
        coeff = np.linalg.solve(wx @ X + penalty, wx @ z)
        residual = np.linalg.norm(X @ coeff - z, axis=1)
        w = 1 / (1 + (residual / scale) ** 2)
    if not np.all(np.isfinite(coeff)):
        raise ValueError("nonfinite motion")
    v, dg = coeff[-2:]
    out = [None, None]
    for j, k in enumerate(cols):
        a = history[k][-1]
        if not m.continuous(a.stamp, t):
            continue
        out[k] = replace(a, stamp=t, y=coeff[j], v=v, gravity=g + dg)
    return tuple(out), residual, w, tags, np.linalg.norm(dg)


HORIZONS = (4.0, 1.2)
EXTRA = 8 * len(HORIZONS)


def candidates(m, t, h, current):
    fits = []
    info = []
    for span in HORIZONS:
        fit = solve(m, t, h, span, 0.1, 0.025) if any(current) else None
        fits.append(fit)
        if fit is None:
            info.extend([0.0] * 8)
        else:
            anchors, residual, w, tags, dg = fit
            last = [residual[tags == k][-1] for k in range(2) if current[k] is not None]
            dv = [
                np.linalg.norm(a.v - b.v)
                for a, b in zip(anchors, current)
                if a is not None and b is not None and b.v is not None
            ]
            info.extend(
                [
                    1.0,
                    len(w) / 16,
                    w.mean(),
                    np.median(residual) * 20,
                    max(last) * 10,
                    min(last) * 10,
                    max(dv, default=0) * 2,
                    dg * 5,
                ]
            )
    return fits, np.clip(info, 0, 10).astype(np.float32)


@dataclass(frozen=True)
class Reward:
    scale_cm: float = 10.0
    tail_cm: float = 15.0
    tail_weight: float = 2.0
    harm_weight: float = 0.4
    tolerance_cm: float = 1.0
    hard_gain: float = 2.0

    def compare(self, errors, reference):
        """Return per-action reward and relative replay weight, never actor features.

        reference is the independent readout, fixed across all incoming states.
        Action support must be identical because an action cannot drop an output
        or extend an observation's valid interval. No reward on unobserved targets.
        """
        e = np.asarray(errors, dtype=float)
        b = np.asarray(reference, dtype=float)
        if (
            e.ndim != 3
            or e.shape[1:] != b.shape
            or b.ndim != 2
            or b.shape[1] != 2
            or len(e) == 0
        ):
            raise ValueError("expected action x query x ring")
        mask = np.isfinite(b)
        if np.isinf(b).any() or np.isinf(e).any() or not np.all(np.isfinite(e) == mask):
            raise ValueError("counterfactual coverage changed")
        if np.any(b[mask] < 0) or np.any(e[:, mask] < 0):
            raise ValueError("negative distance")
        if not mask.any():
            return np.zeros(len(e)), 1.0
        e, b = e[:, mask], b[mask]
        # No clipping of large distances. Penalize the harm to each target
        # separately before averaging, even if the other ring improves.
        risk = lambda d: d + self.tail_weight * np.maximum(0.0, d - self.tail_cm)
        gain = (
            risk(b)
            - risk(e)
            - self.harm_weight * np.maximum(0.0, e - b - self.tolerance_cm)
        )
        rewards = gain.mean(axis=1) / self.scale_cm
        # Greater weight for decisions with materially different outcomes,
        # not for a large absolute error that no legal action can change.
        spread = float(np.ptp(rewards))
        return rewards, 1.0 + self.hard_gain * spread / (1.0 + spread)
