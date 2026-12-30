"""Recurrent full-action Double DQN. A/B use shared weights, including the GRU."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pathlib import Path
from types import SimpleNamespace
import random, copy, json

ROOT = Path(__file__).resolve().parent
COMMON, PER_RING, DIM, N, INCOMING, EXTRA = 7, 21, 49, 7, 6, 16


def require(ok, message):
    if not ok:
        raise ValueError(message)


def weights(name):
    with np.load(ROOT / "models" / f"{name}.npz", allow_pickle=False) as f:
        return {k: torch.from_numpy(v) for k, v in f.items()}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


class SourceQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(PER_RING + COMMON, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.gru = nn.GRU(24, 24, batch_first=True)
        self.track = nn.Sequential(
            nn.Linear(24 + 24 + INCOMING // 2 + 1, 32), nn.SiLU()
        )
        self.symmetric = nn.Sequential(
            nn.Linear(64 + 3, 32), nn.SiLU(), nn.Linear(32, 3)
        )
        self.donor = nn.Sequential(nn.Linear(64 + 3, 32), nn.SiLU(), nn.Linear(32, 1))

    def encode(self, x, h=None):
        b, t = x.shape[:2]
        pair = x[..., : 2 * PER_RING].reshape(b, t, 2, PER_RING)
        shared = x[..., 2 * PER_RING :].unsqueeze(2).expand(b, t, 2, COMMON)
        feat = self.encoder(torch.cat([pair, shared], -1))
        seq, h = self.gru(feat.transpose(1, 2).reshape(2 * b, t, 24), h)
        context = torch.cat([feat, seq.reshape(b, 2, t, 24).transpose(1, 2)], -1)
        return context, h


@dataclass
class Batch:
    inputs: tuple
    rewards: torch.Tensor
    next_node: torch.Tensor
    gamma: torch.Tensor
    weights: torch.Tensor
    index: dict


def pack(records, device, discount=0.95, hard=True):
    """Keep complete recurrent segments. Each edge indexes its own successor."""
    segments = []
    for rec in records:
        for i, s in enumerate(rec.steps):
            if s.reset:
                segments.append([])
            segments[-1].append((rec.name, i, s))
    length = max(map(len, segments))
    x = np.zeros((len(segments), length, DIM), np.float32)
    step = []
    carry = []
    legal = []
    rewards = []
    nxt = []
    gamma = []
    weights = []
    index = {}
    for b, seg in enumerate(segments):
        for i, (name, j, s) in enumerate(seg):
            x[b, i] = s.features
            last = i + 1 == len(seg)
            dt = 0.0 if last else (seg[i + 1][2].t - s.t) * 1e-9
            first_next = len(step) + len(s.nodes)
            elapsed = 0.0 if last else discount ** (dt / 0.2)
            for k, node in enumerate(s.nodes):
                index[name, j, k] = len(step)
                step.append(b * length + i)
                carry.append(node.carry)
                legal.append(node.legal)
                rewards.append(node.reward)
                if not last:
                    require(
                        np.all(
                            (0 <= node.edges[node.legal])
                            & (node.edges[node.legal] < len(seg[i + 1][2].nodes))
                        ),
                        "edge crosses episode",
                    )
                nxt.append(
                    np.where(node.legal & (not last), node.edges + first_next, 0)
                )
                gamma.append(elapsed)
                # Normalize reachability multiplicity; a frame with many possible
                # histories must not outweigh a whole easy trajectory.
                weights.append((node.weight if hard else 1.0) / len(s.nodes))

    def tensor(v, dtype):
        return torch.as_tensor(np.asarray(v), dtype=dtype, device=device)

    return Batch(
        (
            tensor(x, torch.float32),
            tensor(step, torch.long),
            tensor(carry, torch.float32),
            tensor(legal, torch.bool),
        ),
        tensor(rewards, torch.float32),
        tensor(nxt, torch.long),
        tensor(gamma, torch.float32),
        tensor(weights, torch.float32),
        index,
    )


def targets(online, frozen, batch):
    """Select using online Q at each successor, evaluate using target Q there."""
    legal = batch.inputs[-1]
    action = online.masked_fill(~legal, -torch.inf).argmax(-1, keepdim=True)
    bootstrap = frozen.gather(1, action).squeeze(-1)
    return batch.rewards + batch.gamma[:, None] * bootstrap[batch.next_node]


def update(net, frozen, opt, batch):
    q = net(batch.inputs)
    valid = batch.inputs[-1]
    with torch.no_grad():
        td = targets(q, frozen(batch.inputs), batch)
    # All legal alternatives get targets, even if the greedy rollout never picks them.
    pred = q.masked_fill(~valid, 0.0)
    target = td.masked_fill(~valid, 0.0)
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=0.15)
    # Direct, state-relative margin against independent compensation cancels
    # common bootstrapping offsets. Both terms use the same counterfactual TD.
    margin = F.smooth_l1_loss(
        pred - pred[:, :1], target - target[:, :1], reduction="none", beta=0.10
    )
    loss = ((loss + margin * 0.75) * valid).sum(1) / valid.sum(1)
    value = (loss * batch.weights).sum() / batch.weights.sum()
    if not torch.isfinite(value):
        raise FloatingPointError("nonfinite CAMS loss")
    opt.zero_grad(set_to_none=True)
    value.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
    opt.step()
    return value.item()


def roll(rec, policy):
    z = np.full_like(rec.old["independent"], np.nan)
    state = 0
    actions = []
    for i, s in enumerate(rec.steps):
        if s.reset:
            state = 0
        node = s.nodes[state]
        if policy == "independent":
            j = 0
        elif policy == "rule_source":
            j = node.rule
        elif policy == "joint4":
            j = 5 if node.legal[5] else 0
        elif policy == "joint1.2":
            j = 6 if node.legal[6] else 0
        else:
            j = int(policy(rec.name, i, state))
        assert node.legal[j]
        z[s.window] = node.errors[j]
        actions.append(j)
        state = int(node.edges[j])
    np.testing.assert_array_equal(np.isfinite(z), np.isfinite(rec.old["independent"]))
    return z, actions


def records(split):
    for path in sorted((ROOT / "data").glob(split + "_*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            d = SimpleNamespace(**dict(raw))
        steps = []
        node = window = idx = 0
        for i, count in enumerate(d.count):
            size = int(d.size[i])
            nodes = []
            for j in range(count):
                legal = d.legal[node]
                errors = {}
                for a in np.flatnonzero(legal):
                    errors[a] = d.err[idx : idx + size]
                    idx += size
                nodes.append(
                    SimpleNamespace(
                        carry=d.carry[node],
                        legal=legal,
                        edges=d.edges[node],
                        rule=d.rule[node],
                        reward=d.reward[node],
                        weight=d.weight[node],
                        errors=errors,
                    )
                )
                node += 1
            steps.append(
                SimpleNamespace(
                    t=d.time[i],
                    features=d.x[i],
                    extra=d.extra[i],
                    reset=d.reset[i],
                    window=d.window[window : window + size],
                    nodes=nodes,
                )
            )
            window += size
        assert (node, window, idx) == (len(d.legal), len(d.window), len(d.err))
        yield SimpleNamespace(
            name=path.stem, steps=steps, groups=d.group, old={"independent": d.base}
        )


class RobustQ(SourceQ):
    def __init__(self):
        super().__init__()
        self.load_state_dict(weights("initial"))
        self.extension = nn.Sequential(
            nn.Linear(64 + EXTRA + 3, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 2),
        )

    def predict(self, context, carry, legal, extra):
        # The new L/R-invariant outputs use the shared features before the mask.
        track = self.track(
            torch.cat(
                [context, carry.reshape(-1, 2, 3), legal[:, 2:4, None].float()], -1
            )
        )
        z = torch.cat(
            [
                track.mean(1),
                torch.abs(track[:, 0] - track[:, 1]),
                legal[:, [0, 1, 4]].float(),
            ],
            -1,
        )
        shared = self.symmetric(z)
        donor = self.donor(
            torch.cat(
                [
                    track,
                    track.flip(1),
                    legal[:, None, [0, 1, 4]].float().expand(-1, 2, 3),
                ],
                -1,
            )
        ).squeeze(-1)
        new = self.extension(torch.cat([z, extra], -1))
        values = torch.cat([shared[:, :2], donor, shared[:, 2:], new], -1)
        return values.masked_fill(~legal, -torch.inf)

    def forward(self, inputs):
        x, step, carry, extra, legal = inputs
        context, _ = self.encode(x)
        return self.predict(context.reshape(-1, 2, 48)[step], carry, legal, extra)

    @torch.no_grad()
    def step(self, x, carry, legal, extra, h=None):
        tensor = lambda a: torch.from_numpy(a)[None]
        c, h = self.encode(tensor(x)[:, None], h)
        q = self.predict(c[:, 0], tensor(carry), tensor(legal), tensor(extra))
        return int(q.argmax()), h


def batch(data):
    b = pack(data, "cpu", discount=0.95)
    x, step, carry, legal = b.inputs
    extras = np.zeros((x.shape[0] * x.shape[1], EXTRA), np.float32)
    for rec in data:
        for i, s in enumerate(rec.steps):
            extras[step[b.index[rec.name, i, 0]].item()] = s.extra
    b.inputs = x, step, carry, torch.from_numpy(extras)[step], legal
    return b


@torch.no_grad()
def policy(net, b):
    actions = net(b.inputs).argmax(-1).numpy()
    return lambda name, i, j: actions[b.index[name, i, j]]


def stats(a):
    a = np.sort(a[np.isfinite(a)])
    if not len(a):
        return dict(n=0)
    return dict(
        n=len(a),
        mean=float(a.mean()),
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        p99=float(np.percentile(a, 99)),
        worst5=float(a[-int(np.ceil(0.05 * len(a))) :].mean()),
        n15=int((a > 15).sum()),
        n30=int((a > 30).sum()),
    )


def summary(z, g):
    subsets = {"all": g >= 0, "conflict": g == 1, "wait": g == 2, "rest": g == 0}
    return {k: stats(z[m]) for k, m in subsets.items()}


def score(d):
    # Keep the selection objective fixed for every epoch and seed.
    return sum(
        w * (0.3 * d[k]["mean"] + 0.3 * d[k]["p95"] + 0.4 * d[k]["worst5"])
        for k, w in [("all", 0.5), ("conflict", 0.35), ("wait", 0.15)]
    )


def fit(training, val, folder, seed, epochs=40):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = RobustQ()
    target = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    train = training.copy()
    rng.shuffle(train)
    batches = [batch(train[i : i + 8]) for i in range(0, len(train), 8)]
    vb = batch(val)
    g = np.concatenate([r.groups for r in val])
    best = float("inf")
    steps = 0
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        rng.shuffle(batches)
        losses = []
        for b in batches:
            losses.append(update(net, target, opt, b))
            steps += 1
            if steps % 25 == 0:
                target.load_state_dict(net.state_dict())
        net.eval()
        act = policy(net, vb)
        results = [roll(r, act) for r in val]
        d = summary(np.concatenate([v[0] for v in results]), g)
        counts = np.bincount(np.concatenate([v[1] for v in results]), minlength=N)
        rank = score(d)
        report = dict(
            epoch=epoch,
            seed=seed,
            score=rank,
            loss=float(np.mean(losses)),
            val=d,
            counts=counts.tolist(),
        )
        history.append(report)
        if rank < best:
            best = rank
            torch.save(
                dict(weights=net.state_dict(), report=report), folder / f"{seed}.pt"
            )
        if epoch % 10 == 0:
            print(
                "seed",
                seed,
                "epoch",
                epoch,
                "best",
                round(best, 4),
                "actions",
                counts,
                flush=True,
            )
    write_json(folder / f"history_{seed}.json", history)
    return min(history, key=lambda r: r["score"])


def train(folder, epochs=40, seeds=(17, 29, 43)):
    folder.mkdir(exist_ok=False, parents=True)
    train_data = list(records("train"))
    val = list(records("val"))
    assert len(train_data) == 77 and len(val) == 10
    best = min(
        (fit(train_data, val, folder, s, epochs) for s in seeds),
        key=lambda row: row["score"],
    )
    write_json(folder / "selection.json", best)
    print("Selected", best)


@torch.no_grad()
def evaluate():
    net = RobustQ().eval()
    net.load_state_dict(weights("cams"))
    test = list(records("test"))
    actions = policy(net, batch(test))
    groups = np.concatenate([r.groups for r in test])
    for label, method in [
        ("Independent", "independent"),
        ("Rule", "rule_source"),
        ("Fixed 1.2 s", "joint1.2"),
        ("Fixed 4.0 s", "joint4"),
        ("CAMS", actions),
    ]:
        values = [roll(r, method) for r in test]
        d = summary(np.concatenate([z[0] for z in values]), groups)
        print(
            label,
            "P95, P99, high P95, high worst 5%, wait P95 (cm):",
            *(
                round(v, 2)
                for v in (
                    d["all"]["p95"],
                    d["all"]["p99"],
                    d["conflict"]["p95"],
                    d["conflict"]["worst5"],
                    d["wait"]["p95"],
                )
            ),
        )
    assert [d[k]["n"] for k in ["all", "conflict", "wait"]] == [11697, 2126, 340]
    assert [round(d["all"][k], 2) for k in ["p95", "p99"]] == [13.71, 19.43]
    print(
        "Action counts:",
        np.bincount(np.concatenate([z[1] for z in values]), minlength=N),
    )


if __name__ == "__main__":
    import argparse

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    if args.train:
        train(args.train, args.epochs)
    else:
        evaluate()
