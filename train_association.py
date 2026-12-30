"""Shared target encoders and a constrained joint Double DQN."""

from collections import Counter, deque
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from association import ACTIONS, FEATURES, WAIT, episodes, rollout
from pathlib import Path
import copy


class JointQ(nn.Module):
    def __init__(self, recurrent, extra=0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(FEATURES + extra, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
        )
        self.gru = nn.GRU(67, 128, batch_first=True) if recurrent else None
        self.context = nn.Sequential(
            nn.Linear(256 if recurrent else 134, 64), nn.ReLU()
        )
        self.pick = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.wait = nn.Linear(64, 1)

    def forward(self, x, h=None):
        # B x time x target x candidate x feature. Context exchanges both tracks.
        b, length = x.shape[:2]
        valid = x[..., :1] > 0
        enc = self.encoder(x) * valid
        meta = x[..., 0, -3:]
        pooled = torch.cat([enc.amax(dim=-2), meta], -1)
        if self.gru is not None:
            seq = pooled.transpose(1, 2).reshape(2 * b, length, -1)
            # Left padding and uninitialized tracks carry zero hidden state.
            if h is None:
                h = x.new_zeros(1, 2 * b, 128)
            if torch.all(seq[..., -3] > 0):
                seq, h = self.gru(seq, h)
            else:
                outputs = []
                for step in seq.split(1, dim=1):
                    _, h = self.gru(step, h)
                    h = h * step[:, :, -3:-2].transpose(0, 1)
                    outputs.append(h.transpose(0, 1))
                seq = torch.cat(outputs, dim=1)
            pooled = seq.reshape(b, 2, length, 128).transpose(1, 2)
        z = self.context(torch.cat((pooled, pooled.flip(2)), -1))
        q = self.pick(torch.cat((enc, z.unsqueeze(-2).expand_as(enc)), -1)).squeeze(-1)
        return torch.cat((q, self.wait(z)), -1), h


def greedy(q, legal):
    # Joint value decomposition. Mask conflicts before both inference and TD argmax.
    joint = q[..., 0, :, None] + q[..., 1, None, :]
    return joint.flatten(-2).masked_fill(~legal, -torch.inf).argmax(-1)


def gather(q, actions):
    idx = torch.stack((actions // ACTIONS, actions % ACTIONS), -1)
    return q.gather(-1, idx.unsqueeze(-1)).squeeze(-1)


def make_policy(model, epsilon=0.0):
    device = next(model.parameters()).device

    @torch.no_grad()
    def act(x, legal, h):
        q, h = model(torch.as_tensor(x, device=device)[None, None], h)
        if epsilon and random.random() < epsilon:
            return int(random.choice(np.flatnonzero(legal))), h
        return greedy(q[0, 0], torch.as_tensor(legal, device=device)).item(), h

    return act


HARD_WEIGHTS = {"normal": 40, "overlap": 25, "transition": 20, "distractor": 15}


class Replay:
    def __init__(self, capacity=50000, hard=False):
        self.capacity = capacity
        self.traces = deque()
        self.count = 0
        self.hard = hard
        self.buckets = {kind: deque() for kind in HARD_WEIGHTS}
        self.draws = Counter()

    def add(self, trace):
        if self.hard:
            groups = {kind: [] for kind in HARD_WEIGHTS}
            for i in np.flatnonzero(trace.known.any(axis=1)):
                groups[trace.kinds[i]].append(int(i))
            for kind, indices in groups.items():
                if indices:
                    self.buckets[kind].append((trace, indices))
        self.traces.append(trace)
        self.count += len(trace.actions)
        while self.count > self.capacity and len(self.traces) > 1:
            old = self.traces.popleft()
            self.count -= len(old.actions)
            for bucket in self.buckets.values():
                if bucket and bucket[0][0] is old:
                    bucket.popleft()

    def sample_events(self, batch, learn):
        available = [k for k, bucket in self.buckets.items() if bucket]
        kinds = random.choices(available, [HARD_WEIGHTS[k] for k in available], k=batch)
        self.draws.update(kinds)
        for kind in kinds:
            bucket = self.buckets[kind]
            trace, indices = random.choices(bucket, [len(idx) for _, idx in bucket])[0]
            event = random.choice(indices)
            # Put the chosen event inside the TD window, never just in burn-in.
            start = max(0, min(event - learn // 2, len(trace.actions) - learn))
            yield trace, start

    def sample(self, batch, burn, learn, device):
        # Sample scored start points weighted by trace length. Never join two clips.
        if self.hard:
            selected = list(self.sample_events(batch, learn))
        else:
            weights = [len(t.actions) for t in self.traces]
            selected = [
                (t, int(random.choice(np.flatnonzero(t.known.any(axis=1)))))
                for t in random.choices(self.traces, weights, k=batch)
            ]
        length = burn + learn
        x = np.zeros((batch, length + 1, *selected[0][0].states.shape[1:]), np.float32)
        legal = np.zeros((batch, length + 1, ACTIONS**2), bool)
        legal[:, :, WAIT] = True
        a = np.full((batch, learn), WAIT, np.int64)
        r = np.zeros((batch, learn, 2), np.float32)
        g = np.zeros_like(r)
        known = np.zeros_like(r, dtype=bool)
        for b, (t, i) in enumerate(selected):
            lo, hi = max(0, i - burn), min(len(t.actions), i + learn + 1)
            dst = slice(burn + lo - i, burn + hi - i)
            x[b, dst] = t.states[lo:hi]
            legal[b, dst] = t.legal[lo:hi]
            n = min(learn, len(t.actions) - i)
            for dest, src in (
                (a, t.actions),
                (r, t.rewards),
                (g, t.gamma),
                (known, t.known),
            ):
                dest[b, :n] = src[i : i + n]
        return tuple(
            torch.as_tensor(v, device=device) for v in (x, legal, a, r, g, known)
        )


def update(net, frozen, opt, memory, batch, burn, learn):
    device = next(net.parameters()).device
    x, legal, actions, rewards, gamma, known = memory.sample(batch, burn, learn, device)
    with torch.no_grad():
        # Reconstruct online and target memory independently from the same history.
        h = net(x[:, :burn])[1] if burn else None
        target_h = frozen(x[:, :burn])[1] if burn else None
    q, _ = net(x[:, burn:], h)
    with torch.no_grad():
        target_q, _ = frozen(x[:, burn:], target_h)
        chosen = greedy(q[:, 1:], legal[:, burn + 1 :])
        td = rewards + gamma * gather(target_q[:, 1:], chosen)
    value = gather(q[:, :-1], actions)
    loss = F.smooth_l1_loss(value[known], td[known])
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid Double DQN loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
    opt.step()
    return loss.item()


def wrong_rate(metrics):
    outputs = sum(m["correct"] + m["wrong"] for m in metrics.values())
    return sum(m["wrong"] for m in metrics.values()) / outputs if outputs else None


def ranks(metrics, limit):
    wrong = sum(v["wrong"] for v in metrics.values())
    correct = sum(v["correct"] for v in metrics.values())
    cover = [v["correct"] / v["solvable"] for v in metrics.values()]
    rate = wrong_rate(metrics)
    scores = {
        "safe": (-wrong, min(cover), sum(cover)),
        "coverage": (
            correct / sum(v["solvable"] for v in metrics.values()),
            min(cover),
            -wrong,
        ),
    }
    if rate is not None and rate <= limit:
        scores["balanced"] = (min(cover), sum(cover), -wrong)
    return scores


def validate(net):
    scores = {}
    for i, ep in enumerate(episodes("val")):
        _, rows = rollout(ep, make_policy(net))
        for k, items in enumerate(rows):
            m = Counter(r[2] for r in items)
            m["solvable"] = sum(r[3] for r in items)
            scores[i, k] = m
    return ranks(scores, 0.003)


def train(folder, epochs=40, smoke=False):
    random.seed(17)
    torch.manual_seed(17)
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=False, parents=True)
    net = JointQ(True)
    frozen = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    memory = Replay()
    updates = budget = 0
    best = {}
    data = list(episodes("train")) if not smoke else [next(episodes("train"))]
    for epoch in range(1, epochs + 1):
        order = list(range(len(data)))
        random.shuffle(order)
        epsilon = max(0.05, 0.4 * (1 - (epoch - 1) / (epochs * 0.7)))
        net.train()
        for i in order:
            traces, _ = rollout(data[i], make_policy(net, epsilon))
            for tr in traces:
                memory.add(tr)
                budget += int(tr.known.any(axis=1).sum())
            while budget >= 4 * 48:
                loss = update(net, frozen, opt, memory, 4, 16, 48)
                updates += 1
                if updates % 200 == 0:
                    frozen.load_state_dict(net.state_dict())
                budget -= 4 * 48
                if smoke:
                    print("RAISE one update, loss", loss)
                    return
        if smoke:
            raise ValueError("No training data")
        net.eval()
        for label, rank in validate(net).items():
            if label not in best or rank > best[label]:
                best[label] = rank
                np.savez_compressed(
                    folder / (label + ".npz"),
                    **{k: v.detach().numpy() for k, v in net.state_dict().items()},
                )
                print("Updated", label, "at epoch", epoch, rank, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    train(args.folder, args.epochs, args.smoke)
