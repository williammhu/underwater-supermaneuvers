"""Float32 CPU deployment of the exact PyTorch RAISE inference equations."""

import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


class Actor:
    def __init__(self):
        self.w = dict(np.load(ROOT / "models/raise.npz", allow_pickle=False))
        self.h = np.zeros((2, 128), np.float32)

    def linear(self, x, k):
        return x @ self.w[k + ".weight"].T + self.w[k + ".bias"]

    def step(self, x, legal):
        a = np.maximum(self.linear(x, "encoder.0"), 0)
        enc = np.maximum(self.linear(a, "encoder.2"), 0) * (x[:, :, :1] > 0)
        obs = np.concatenate([enc.max(1), x[:, 0, -3:]], 1)
        w = self.w

        def gates(z, k):
            return np.split(
                z @ w["gru.weight_" + k + "_l0"].T + w["gru.bias_" + k + "_l0"], 3, 1
            )

        r, z, n = gates(obs, "ih")
        R, Z, N = gates(self.h, "hh")
        u = sigmoid(z + Z)
        self.h = (u * self.h + (1 - u) * np.tanh(n + sigmoid(r + R) * N)) * obs[
            :, -3:-2
        ]
        ctx = np.maximum(
            self.linear(np.concatenate([self.h, self.h[::-1]], 1), "context.0"), 0
        )
        mix = np.concatenate([enc, np.broadcast_to(ctx[:, None, :], enc.shape)], 2)
        val = self.linear(np.maximum(self.linear(mix, "pick.0"), 0), "pick.2")[:, :, 0]
        q = np.concatenate([val, self.linear(ctx, "wait")], 1)
        joint = (q[0, :, None] + q[1, None, :]).ravel()
        joint[~legal] = -np.inf
        return int(joint.argmax()), q


from dataclasses import dataclass
from collections import deque
import numpy as np

SLOTS = 9
HOLD = SLOTS
GEO_WIDTH = 14


@dataclass
class Fit:
    pair: tuple
    center: np.ndarray
    normal: np.ndarray
    rms: float
    coverage: float


def fits(frame):
    result = []
    for cand in frame["candidates"] or []:
        if (
            not cand["available"]
            or not cand.get("single_pose_available")
            or not cand.get("modes")
        ):
            continue
        m = cand["modes"][0]
        c, n = np.asarray(m["center"], float), np.asarray(m["normal"], float)
        rms = float(m["rms_px"])
        if (
            c.shape != (3,)
            or n.shape != (3,)
            or not np.isfinite([*c, *n, rms]).all()
            or c[2] <= 0
            or np.linalg.norm(n) < 1e-8
            or rms < 0
        ):
            continue
        pair = tuple(cand["pair"])
        if len(pair) != 2 or not all(type(i) is int and 0 <= i < 3 for i in pair):
            raise ValueError(f"unexpected detector pair {pair}")
        coverage = []
        arcs = frame.get("arc_quality")
        if arcs and all(len(arcs[e]) > i for e, i in enumerate(pair)):
            coverage = [
                arcs[e][i].get(key)
                for e, i in enumerate(pair)
                for key in ("coverage_inner", "coverage_outer")
            ]
        cov = (
            min(coverage)
            if coverage and all(x is not None and np.isfinite(x) for x in coverage)
            else -1.0
        )
        result.append(Fit(pair, c, n / np.linalg.norm(n), rms, cov))
    if len({x.pair for x in result}) != len(result):
        raise ValueError("duplicate candidate pair")
    return result


class Track:
    def __init__(self, stamp, seed):
        self.stamp = stamp
        self.last = seed
        self.velocity = np.zeros(3)

    def observe(self, stamp, options):
        age = (stamp - self.stamp) * 1e-9
        if age <= 0:
            raise ValueError("track must advance in exposure order")
        state = np.zeros((SLOTS, GEO_WIDTH), dtype=np.float32)
        for j, fit in enumerate(options):
            offset = fit.center - self.last.center
            error = offset - self.velocity * min(age, 0.4)
            state[j] = np.clip(
                [
                    1,
                    *fit.center,
                    *offset,
                    *error,
                    abs(np.dot(fit.normal, self.last.normal)),
                    fit.rms / 5,
                    fit.coverage,
                    age,
                ],
                -8,
                8,
            )
        return state

    def accept(self, stamp, fit):
        elapsed = (stamp - self.stamp) * 1e-9
        self.velocity = np.clip((fit.center - self.last.center) / elapsed, -4, 4)
        self.last, self.stamp = fit, stamp


WIDTH = 34


def descriptor(eyes, pair):
    views = []
    for eye, i in zip(eyes, pair):
        x, y, u, v = eye[i]["bbox"]
        # Normalize position/extent and compare the ring to other visible detections.
        height = max(v - y, 1.0)
        neighbors = [b["bbox"] for j, b in enumerate(eye) if i != j]
        if neighbors:
            # Closest in the image plane, including reflections and edge detections.
            other = min(
                neighbors,
                key=lambda b: np.hypot(x + u - b[0] - b[2], y + v - b[1] - b[3]),
            )
            ratio = np.log(height / max(other[3] - other[1], 1.0))
        else:
            ratio = 0.0
        views.append([(x + u) / 1920, (y + v) / 1200, np.log(height / 200), ratio])
    return np.asarray(views).ravel()


ACTIONS = SLOTS + 1
WAIT = ACTIONS**2 - 1
GAP_NS = 100_000_000
CONF = 0.50
FEATURES = WIDTH + 3  # initialized, age, elapsed exposure time (including empty views)


@dataclass
class Frame:
    stamp: int
    opts: list
    visual: list
    labels: tuple
    legal: np.ndarray
    replay_kind: str = "normal"


def legal_pairs(pairs):
    # Even different stereo candidates may share a single image detection.
    legal = np.zeros((ACTIONS, ACTIONS), dtype=bool)
    legal[HOLD, HOLD] = True
    for i, (l, r) in enumerate(pairs):
        legal[i, HOLD] = legal[HOLD, i] = True
        for j, (u, v) in enumerate(pairs):
            legal[i, j] = l != u and r != v
    return legal


class Memory:
    def __init__(self, f, j, ring_history=False):
        self.track = Track(f.stamp, f.opts[j])
        if ring_history:
            self.track.visual_history = deque([(f.stamp, f.opts[j])])
        self.start = f.visual[j]
        self.recent = deque([self.start], maxlen=3)

    def write(self, f, j):
        if j != HOLD:
            self.track.accept(f.stamp, f.opts[j])
            if hasattr(self.track, "visual_history"):
                history = self.track.visual_history
                history.append((f.stamp, f.opts[j]))
                while f.stamp - history[0][0] > 1_000_000_000:
                    history.popleft()
            self.recent.append(f.visual[j])

    def observe(self, f, x, dt):
        x[:, :14] = self.track.observe(f.stamp, f.opts)
        x[:, WIDTH:] = [1.0, min(8.0, (f.stamp - self.track.stamp) * 1e-9), dt]
        mean = np.mean(self.recent, axis=0)
        for j, v in enumerate(f.visual):
            x[j, 14:WIDTH] = np.concatenate(
                (v, v - self.start, (v - mean)[[0, 1, 4, 5]])
            )


def action_mask(f, active, reserved):
    mask = f.legal.copy()
    for t in range(2):
        if not active[t]:
            if t == 0:
                mask[:HOLD, :] = False
            else:
                mask[:, :HOLD] = False
        if t in reserved:
            # The other track cannot claim a detection used for initialization.
            if t == 0:
                mask[HOLD, :] &= f.legal[reserved[t], :]
            else:
                mask[:, HOLD] &= f.legal[:, reserved[t]]
    return mask.flatten()


def score(f, target, choice, cost):
    truth = f.labels[target]
    pair = f.opts[choice].pair if choice != HOLD else None
    solvable = any(o.pair == truth for o in f.opts)
    if truth is None:
        status, reward = "unknown", 0.0
    elif pair is None:
        status, reward = "hold", -cost if solvable else 0.0
    elif pair == truth:
        status, reward = "correct", 1.0
    else:
        status, reward = "wrong", -3.0
    return (f.stamp, status, solvable, pair, truth), reward


@dataclass
class Trace:
    states: np.ndarray
    legal: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    known: np.ndarray
    gamma: np.ndarray
    kinds: tuple = ()


def rollout(episode, policy, cost=0.5, log=None):
    """Policy sees only observations and legal actions, never the identity references."""
    frames, seeds = episode

    tracks = [None, None]
    rows = [[], []]
    traces = []
    hidden = None
    n = len(frames)
    states = np.zeros((n, 2, SLOTS, FEATURES), np.float32)
    legal = np.zeros((n, ACTIONS**2), bool)
    actions = np.full(n, WAIT, np.int64)
    rewards = np.zeros((n, 2), np.float32)
    known = np.zeros((n, 2), bool)
    gamma = np.zeros((n, 2), np.float32)
    start = 0
    for i, f in enumerate(frames):
        gap = i == 0 or f.stamp - frames[i - 1].stamp > GAP_NS
        dt = 0.0 if gap else (f.stamp - frames[i - 1].stamp) * 1e-9
        if gap:
            start = i
            hidden = None
            for track in tracks:
                if track is not None:
                    track.track.velocity.fill(0.0)
        reserved = {t: j for t, (k, j) in seeds.items() if k == i}
        if len(reserved) == 2 and not f.legal[reserved[0], reserved[1]]:
            raise ValueError("Conflicting seed identities")
        active = [x is not None for x in tracks]
        for t, track in enumerate(tracks):
            if active[t]:
                track.observe(f, states[i, t, :, :FEATURES], dt)
        legal[i] = action_mask(f, active, reserved)
        if any(active):
            actions[i], hidden = policy(states[i], legal[i], hidden)
        if not legal[i, actions[i]]:
            raise ValueError("Illegal joint assignment")
        choices = divmod(int(actions[i]), ACTIONS)
        for t, j in enumerate(choices):
            if t in reserved:
                tracks[t] = Memory(f, reserved[t], False)
            elif active[t]:
                tracks[t].write(f, j)
                result, reward = score(f, t, j, cost)
                rows[t].append((i, *result))
                known[i, t] = result[1] != "unknown"
                rewards[i, t] = reward
                if log is not None:
                    log(t, rows[t][-1], f.opts[j] if j != HOLD else None)
        end = i + 1 == n or frames[i + 1].stamp - f.stamp > GAP_NS
        seconds = dt if end else (frames[i + 1].stamp - f.stamp) * 1e-9
        units = seconds / 0.2
        rewards[i] *= units
        if not end:
            gamma[i] = 0.95**units
        else:
            if not dt:
                known[i] = False  # isolated exposure has no measured interval
            section = slice(start, i + 1)
            gamma[start:i] *= known[start + 1 : i + 1]
            if known[section].any():
                traces.append(
                    Trace(
                        *(
                            a[section]
                            for a in (states, legal, actions, rewards, known, gamma)
                        ),
                        kinds=tuple(x.replay_kind for x in frames[section]),
                    )
                )
    return traces, rows


def episodes(split):
    for path in sorted((ROOT / "data").glob(f"assoc_{split}_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            a = dict(data)
        frames = []
        seeds = {}
        offset = 0
        for i, (t, n) in enumerate(zip(a["time"], a["count"])):
            for k, j in enumerate(a["seed"][i]):
                if j >= 0:
                    seeds[k] = (i, int(j))
            sl = slice(offset, offset + n)
            pairs = list(map(tuple, a["pair"][sl]))
            opts = [
                Fit(pair, v[:3], v[3:6], v[6], v[7])
                for pair, v in zip(pairs, a["features"][sl])
            ]
            labels = tuple(None if p[0] == -2 else tuple(p) for p in a["labels"][i])
            frames.append(
                Frame(int(t), opts, a["visual"][sl], labels, legal_pairs(pairs))
            )
            offset += n
        assert offset == len(a["pair"]) and len(seeds) == 2
        yield frames, seeds


def evaluate():
    results = []
    for frames, seeds in episodes("test"):
        tracks = [None, None]
        net = Actor()
        for i, f in enumerate(frames):
            init = {k: j for k, (idx, j) in seeds.items() if idx == i}
            mask = action_mask(f, [tr is not None for tr in tracks], init)
            dt = (f.stamp - frames[i - 1].stamp) * 1e-9 if i else 0.0
            state = np.zeros((2, SLOTS, FEATURES), np.float32)
            for k, tr in enumerate(tracks):
                if tr is not None:
                    tr.observe(f, state[k], dt)
            # Historical sparse evaluation resets GRU state at long gaps.
            if dt > 0.100:
                net.h.fill(0.0)
            a, _ = net.step(state, mask)
            for k, j in enumerate(divmod(a, ACTIONS)):
                if k in init:
                    tracks[k] = Memory(f, init[k])
                elif tracks[k] is not None:
                    results.append(score(f, k, j, 0.5)[0])
                    tracks[k].write(f, j)
    scored = [r for r in results if r[1] != "unknown"]
    correct = sum(r[1] == "correct" for r in scored)
    wrong = sum(r[1] == "wrong" for r in scored)
    waits = sum(r[1] == "hold" and not r[2] for r in scored)
    f1 = 2 * correct / (correct + wrong + sum(r[2] for r in scored))
    print(
        "RAISE decisions, scored, correct matches, correct waits, wrong matches, F1:",
        len(results),
        len(scored),
        correct,
        waits,
        wrong,
        f1,
    )
    assert (len(results), len(scored), correct, waits, wrong) == (803, 792, 691, 101, 0)


if __name__ == "__main__":
    evaluate()
