from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "data"


def evaluate():
    with np.load(ROOT / "association_counts.npz", allow_pickle=False) as d:
        status = d["status"]
        solvable = d["solvable"]
    print("Table II(a): F1 (%), correct matches, correct waits, wrong matches")
    for name, col in zip(
        ["Stereo IoU", "3D-NN", "Feedforward", "Wait -1", "RAISE"], status.T
    ):
        correct = (col == 3).sum()
        wrong = (col == 1).sum()
        waits = ((col == 2) & ~solvable).sum()
        assert (col != 0).sum() == 792
        available = solvable[col != 0].sum()
        print(
            name,
            round(200 * correct / (correct + wrong + available), 2),
            correct,
            waits,
            wrong,
        )
    print("Table III(a): hold and gyro-only P95 and P99 (cm)")
    with np.load(ROOT / "comparisons.npz", allow_pickle=False) as d:
        for k in ["hold", "gyro"]:
            assert len(d[k]) == 11697
            print(k, np.percentile(d[k], [95, 99]).round(2))


if __name__ == "__main__":
    evaluate()
