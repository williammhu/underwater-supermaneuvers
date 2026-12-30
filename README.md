# Self-Localization and Relative Obstacle Pose Estimation During Underwater Supermaneuvers

Chuanjing Hu, Hang Xu, Likang Song, Song Xia, and Dixia Fan · Westlake University

This repository contains research code and processed numerical data for the paper. The Python examples run offline on CPU. No camera, robot, ROS installation, or network access is needed after installation.

## Reproduce the results

Use a fresh Python environment. We tested Python 3.13, NumPy 2.5.4 and PyTorch 2.9.1 on CPU. Install the dependencies and run the scripts from the repository root.

```sh
python -m pip install -r requirements.txt
python association.py
python diameter.py
python comparisons.py
python cams.py
python tal/gravity.py
```

| Paper result | Command | What is recomputed |
| --- | --- | --- |
| Table II(a) | `python association.py` | Replay the RAISE policy on the selected stereo candidates. Of 803 post-initialization decisions, 11 have unresolved labels. The remaining 792 comprise 691 correct assignments and 101 correct waits. |
| Table II(b) | `python diameter.py` | Fit the robust regression and replay the temporal median on 56,632 held-out observations. The four MAEs are 1.972, 1.962, 0.958 and 0.648 cm. |
| Tables II(a) and III(a) | `python comparisons.py` | Aggregate recorded assignment outcomes and receiver errors for the comparison methods. |
| Tables III and VI | `python cams.py` | Run the seven-action policy over the saved transition graphs. Compare independent, rule-based, fixed-window and adaptive motion selection on 11,697 common valid ring queries. CAMS gives P95 13.71 cm and P99 19.43 cm. |
| Section IV | `python tal/gravity.py` | Check fixed-tilt stereo reprojection against a synthetic pose. This is a solver test. It does not reproduce Table I. |

The association and diameter experiments use distinct protocols. Association tests the match-or-wait decision under onboard sampling. Diameter estimation starts from fixed unique stereo fits and links observations using boxes in both views. A match score does not measure size accuracy.

## Training

Use a new directory for each run. The commands below write local checkpoints and leave the released weights unchanged.

```sh
python train_association.py results/raise --smoke
python train_association.py results/raise_full
python cams.py --train results/cams
```

**RAISE** (Ring Association and Invariance-based Size Estimation) uses a recurrent Double DQN for identity assignment. `association.py` contains the NumPy inference path, candidate features, joint action mask, reward and rollout. `train_association.py` uses PyTorch for both training and action selection, with 80 training recordings and 10 validation recordings at full rate. The released epoch-21 weights come from the original training run. The portable training path can differ numerically from the original CPU rollout. The smoke test performs one gradient update. The ten sparse test recordings are for the separate onboard-sampling comparison. Only this sparse replay resets the GRU alone at gaps longer than 100 ms while retaining track velocities. Full-rate training also clears velocities at segment boundaries.

**CAMS** (Consistency-Aware Motion Sharing) starts from the five-action checkpoint at epoch 24. It adds a 4.0 s and a 1.2 s robust fit to the action set. `motion.py` implements the fit, quality features and reward. The released graphs already contain these quantities. Training uses 77 recordings and validates on 10. Three additional recordings were reserved for a sensitivity analysis and are excluded. The 10 test recordings are used only for evaluation by the supplied scripts. Across seeds 17, 29 and 43 and 40 epochs each, the validation criterion selects seed 43 at epoch 6. In our CPU check all 24 parameter arrays matched the supplied checkpoint exactly. Results on other libraries or architectures may vary.

**TAL** (Turn-Aware Localization) uses gyroscope prediction to anticipate loss of image coverage and constrains stereo map alignment with the tilt from odometry. The C++ source in [tal](tal/) is an OpenVINS frontend component, with headers for the gyro prior and image operations. It requires the OpenVINS camera and sensor interfaces, Eigen and OpenCV on Linux. It is provided for inspection and integration. The standalone Python version of the gravity solver accepts user-supplied rectified projections and stereo transforms. No deployment settings are included.

## Data and scope

[Data layout](DATA.md) describes each numerical array. The archive contains derived features, transition graphs, size observations, evaluation outcomes and policy weights. Replay begins after the visual frontend. Raw video, sensor bags, wall maps, device configurations, the complete Jetson workspaces and the full self-localization trial set are excluded. The seven-action CAMS results are offline replay results. The scripts do not benchmark Jetson latency or establish independent ground-truth accuracy.

## Attribution

The C++ files under `tal/` are covered by GPL-3.0-or-later. See [tal/COPYING](tal/COPYING) and the notices in the files. The frontend extends [OpenVINS](https://github.com/rpng/open_vins) and credits the optical-flow implementation in [VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/tree/be55a937a57436548ddfb1bd324bc1e9a9e828e0). This distribution contains source components only and no compiled binaries.

For questions about the paper, contact Dixia Fan at fandixia@westlake.edu.cn.
