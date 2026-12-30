# Numerical data layout

All NPZ archives contain numeric or Boolean arrays and can be opened with `numpy.load(path, allow_pickle=False)`. Time is relative to the first included exposure in each recording, in nanoseconds. File suffixes identify records within each export. Do not join the experiments by suffix. The evaluation groups, thresholds and losses are described in the paper.

## RAISE association

Each `data/assoc_{train,val,test}_*.npz` is one sequence. Training and validation are full-rate. Test files contain the exposures selected by the onboard replay.

- `time` and `count` give exposure times and the lengths of the contiguous slices of candidate rows.
- `pair` contains local left and right detection indices. `features` contains camera-frame center (m), unit normal, RMS reprojection error (px) and arc coverage. `visual` contains the eight descriptor values used in the track history.
- `seed` is the initialization candidate index for each ring or −1. `labels` contains the reference pair, with (−1, −1) for absence and (−2, −2) for an unresolved or unscored identity. Labels are excluded from the network inputs.
- `models/raise.npz` contains the recurrent network weights. `data/association_counts.npz` contains per-decision solvability and outcomes for the five rows of Table II(a). The status codes 0, 1, 2 and 3 denote unknown, wrong assignment, wait and correct assignment.

## RAISE diameter

- `data/size_train.npz` contains 53,653 quality-filtered observations from 50 recordings. The columns of X are depth, squared normalized image radius, squared sine and fourth power of the sine of the viewing angle, each centered by its track median. The response y is the log ratio of the fitted opening diameter to its track median. No reference diameter enters the fit.
- `data/size_test.npz` contains 50 held-out recordings. Each measurement row stores the inner and outer diameters (cm), depth (m), angle (degrees), arc coverage and RMS reprojection error (px). The two boxes are ordered left then right, each as xmin, ymin, xmax, ymax in pixels. The precomputed squared normalized radius avoids a calibration dependency. Only scoring uses the 56 cm reference opening.

## CAMS

Each `data/{train,val,test}_*.npz` stores one fixed-association decision graph. The policy acts on measured features, previous predictions and availability. Errors and rewards are kept separate from these inputs.

- `x` and `extra` are the 49 state and 16 fit-quality features per step. `time`, `reset` and `count` give timestamps, episode starts and the number of reachable nodes per step.
- `carry` is the six-element previous prediction descriptor per node. `legal`, `edges`, `rule`, `reward` and `weight` give the action mask, next local node indices, rule action, immediate rewards and training weight. The first node is used after each reset.
- Action order is independent, rotation only, share A, share B, mean, joint 4.0 s, joint 1.2 s. An unavailable fixed-window fit falls back to independent propagation.
- `size` partitions `window` into the receiver query indices for each step. `err` concatenates two-ring error blocks in step, node and legal-action order, each with that step's window length. Errors are in cm. NaNs indicate an unavailable ring. `base` stores the independent errors and `group` identifies ordinary (0), high-disagreement (1) and waiting-ring (2) queries. The replay checks identical coverage.
- `models/initial.npz` and `models/cams.npz` hold the five- and seven-action weights. `data/comparisons.npz` contains the pooled hold and gyroscope-only errors in cm on the same valid query set.
