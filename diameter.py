"""Size readout for already-associated current stereo observations, no pose overwrite.
Lengths of inner/outer share units. Depth must be metres and timestamps nanoseconds.
Only the silhouette solution is used. Calibration, world pose and motion are untouched.
"""

from dataclasses import dataclass, field
from collections import deque
from math import sin, radians, exp, isfinite
from statistics import median
import numpy as np
from pathlib import Path


@dataclass(frozen=True)
class Measurement:
    inner: float
    outer: float
    z: float
    angle: float
    coverage: float
    rms: float
    left: tuple
    right: tuple
    radius2: float


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return (
        w
        * h
        / max(
            1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
        )
    )


def agree(a, b):
    return min(iou(a.left, b.left), iou(a.right, b.right))


def projected_match(m, t, stamp):
    # A thin ring can abruptly change apparent width. Its longer image axis
    # should remain continuous over this short interval even at grazing views.
    dt_s = (stamp - t.stamp) * 1e-9
    for a, b in [(m.left, t.m.left), (m.right, t.m.right)]:
        u = max(a[2] - a[0], a[3] - a[1])
        v = max(b[2] - b[0], b[3] - b[1])
        if abs(u - v) > min(u, v) * (0.08 + 0.8 * dt_s):
            return 0.0
    if abs(m.angle - t.m.angle) > 10 + 90 * dt_s:
        return 0.0
    if (
        max(m.angle, t.m.angle) < 70
        and abs(m.z - t.m.z) > 0.10 * min(m.z, t.m.z) + dt_s
    ):
        return 0.0
    direct = agree(m, t.m)
    if t.previous is None or direct < 0.12:
        return direct
    ts, prev = t.previous
    dt = (stamp - t.stamp) / (t.stamp - ts)
    if dt > 4:
        return direct

    def predict(old, new):
        du = dt * (new[0] + new[2] - old[0] - old[2]) / 2
        dv = dt * (new[1] + new[3] - old[1] - old[3]) / 2
        return (new[0] + du, new[1] + dv, new[2] + du, new[3] + dv)

    moving = min(
        iou(m.left, predict(prev.left, t.m.left)),
        iou(m.right, predict(prev.right, t.m.right)),
    )
    return max(direct, moving - 0.10)


def best(values):
    if not values:
        return None
    top = max(values)
    if top < 0.50 or sum(x > top - 0.12 for x in values) > 1:
        return None
    return values.index(top)


@dataclass
class Track:
    stamp: int
    m: Measurement
    previous: tuple = None
    token: tuple = None
    samples: deque = field(default_factory=lambda: deque(maxlen=121))


@dataclass(frozen=True)
class Estimate:
    inner: float
    outer: float
    single_inner: float
    single_outer: float
    support: int
    status: str
    track: tuple = None


class SizeReader:
    """One instance per run and continuous epoch. Call once per stereo frame.
    No identifier, previous refined output, label, or reference dimension is consumed.
    """

    def __init__(self, beta):
        self.beta = beta
        self.tracks = []
        self.last = None

    def reset(self):
        self.tracks = []
        self.last = None

    def step(self, stamp, measurements):
        if self.last is not None and stamp <= self.last:
            raise ValueError("Non-monotone exposure or epoch change. Reset first.")
        self.last = stamp
        tracks = [t for t in self.tracks if stamp - t.stamp <= 150_000_000]
        scores = [[projected_match(m, t, stamp) for t in tracks] for m in measurements]
        parents = [best(list(col)) for col in zip(*scores)]
        self.tracks = []
        used = set()
        out = []
        for i, m in enumerate(measurements):
            if not (
                0 < m.inner < m.outer
                and 0 < m.z
                and 0 <= m.angle <= 90
                and all(
                    isfinite(x)
                    for x in [
                        m.inner,
                        m.outer,
                        m.z,
                        m.angle,
                        m.coverage,
                        m.rms,
                        *m.left,
                        *m.right,
                    ]
                )
            ):
                raise ValueError("Invalid stereo fit")
            q = sin(radians(m.angle)) ** 2
            x = (m.z, m.radius2, q, q * q)
            change = -sum(u * v for u, v in zip(x, self.beta))
            if not (0.4 <= m.z <= 2.5 and x[1] <= 0.9 and abs(change) <= 0.10):
                out.append(
                    Estimate(m.inner, m.outer, m.inner, m.outer, 0, "outside_domain")
                )
                continue
            scale = exp(change)
            di, do = m.inner * scale, m.outer * scale
            j = best(scores[i])
            if j is not None and parents[j] == i:
                tr = tracks[j]
                used.add(j)
                tr.previous = (tr.stamp, tr.m)
                tr.stamp = stamp
                tr.m = m
            else:
                tr = Track(stamp, m)
                tr.token = (stamp, i)
            self.tracks.append(tr)
            hist = tr.samples
            while hist and stamp - hist[0][0] > 2_000_000_000:
                hist.popleft()
            strong = (
                m.coverage >= 0.60 and m.rms <= 1.5
                if m.angle < 75
                else m.coverage >= 0.50 and m.rms <= 0.85
            )
            if strong:
                hist.append((stamp, di, do))
            if len(hist) >= 5:
                hi = median(s[1] for s in hist)
                ho = median(s[2] for s in hist)
                if abs(di / hi - 1) > 0.30:
                    tr.samples.clear()
                    tr.token = (stamp, i)
                    out.append(
                        Estimate(di, do, di, do, 0, "size_discontinuity", tr.token)
                    )
                else:
                    out.append(
                        Estimate(
                            hi,
                            ho,
                            di,
                            do,
                            len(hist),
                            "consensus" if strong else "weak_current",
                            tr.token,
                        )
                    )
            else:
                out.append(Estimate(di, do, di, do, len(hist), "single", tr.token))
        # A track with competing overlaps must not be revived after a split.
        self.tracks.extend(
            t
            for j, t in enumerate(tracks)
            if j not in used and all(row[j] < 0.25 for row in scores)
        )
        return out


ROOT = Path(__file__).resolve().parent


def fit():
    with np.load(ROOT / "data/size_train.npz", allow_pickle=False) as data:
        X, y = data["X"], data["y"]
    weights = np.ones(len(y))
    assert np.linalg.matrix_rank(X) == X.shape[1]
    for i in range(15):
        beta = np.linalg.lstsq(X * weights[:, None], y * weights, rcond=None)[0]
        weights = (1 + ((y - X @ beta) / 0.01) ** 2) ** (-0.25)

    return beta


def evaluate():
    beta = fit()
    print("Diameter coefficients", beta)
    with np.load(ROOT / "data/size_test.npz", allow_pickle=False) as data:
        a = dict(data)
    x = a["measurements"]
    results = []
    raw = []
    baseline = SizeReader(np.zeros_like(beta))
    reader = SizeReader(beta)
    cuts = np.flatnonzero((np.diff(a["run"]) != 0) | (np.diff(a["time"]) != 0)) + 1
    for ii in np.split(np.arange(len(x)), cuts):
        i = ii[0]
        if i == 0 or a["run"][i] != a["run"][i - 1]:
            reader.reset()
            baseline.reset()
        obs = [
            Measurement(
                *x[j],
                tuple(a["boxes"][j, :4]),
                tuple(a["boxes"][j, 4:]),
                a["radius2"][j],
            )
            for j in ii
        ]
        raw.extend(baseline.step(int(a["time"][i]), obs))
        results.extend(reader.step(int(a["time"][i]), obs))
    estimates = np.column_stack(
        [
            x[:, 0],
            [r.inner for r in raw],
            [r.single_inner for r in results],
            [r.inner for r in results],
        ]
    )
    errors = np.abs(estimates - 56.0)
    print(
        "Diameter MAE (cm) for contour, raw median, single frame, temporal correction"
    )
    for lo, hi in [(0, 30), (30, 60), (60, 91), (0, 91)]:
        rows = (x[:, 3] >= lo) & (x[:, 3] < hi)
        print(lo, hi, rows.sum(), errors[rows].mean(0).round(3))
    assert len(results) == 56632
    np.testing.assert_allclose(
        errors.mean(0), [1.972, 1.962, 0.958, 0.648], atol=0.0005
    )


if __name__ == "__main__":
    evaluate()
