"""Portable NumPy version of the onboard fixed-tilt stereo solver.
The transforms rig['left'] and rig['right'] map the reference camera to each eye.
The K matrices are for rectified image coordinates. Supply your own calibration.
"""

import numpy as np

SIDES = ("left", "right")


def validate_transform(T):
    T = np.asarray(T, dtype=float)
    if (
        T.shape != (4, 4)
        or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid camera transform")
    R = T[:3, :3]
    if np.linalg.det(R) <= 0 or not np.allclose(R.T @ R, np.eye(3), atol=1e-5):
        raise ValueError("Invalid orientation")
    return T


def yaw_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def project(T_WL, points, eyes, rig, Ks, with_jacobian=False, prepared=None):
    """Joint pixels/J wrt [dp_world,dtheta_left(right)] at the left point."""
    R = T_WL[:3, :3]
    p = T_WL[:3, 3]
    local = (points - p) @ R
    if prepared is None:
        Q = np.asarray([rig[SIDES[i]][:3, :3] for i in eyes])
        b = np.asarray([rig[SIDES[i]][:3, 3] for i in eyes])
        K = np.asarray([Ks[SIDES[i]] for i in eyes])
    else:
        Q, b, K = prepared
    cam = np.einsum("nij,nj->ni", Q, local) + b
    if np.any(cam[:, 2] <= 1e-6) or not np.isfinite(cam).all():
        raise ValueError("nonpositive_depth")
    x, y, z = cam.T
    fx = K[:, 0, 0]
    fy = K[:, 1, 1]
    pixels = np.column_stack((fx * x / z + K[:, 0, 2], fy * y / z + K[:, 1, 2]))
    if not with_jacobian:
        return pixels
    S = np.zeros((len(points), 3, 3))
    a, c, d = local.T
    S[:, 0, 1] = -d
    S[:, 0, 2] = c
    S[:, 1, 0] = d
    S[:, 1, 2] = -a
    S[:, 2, 0] = -c
    S[:, 2, 1] = a
    J3 = np.concatenate((-Q @ R.T, Q @ S), axis=2)
    Jp = np.zeros((len(points), 2, 3))
    Jp[:, 0, 0] = fx / z
    Jp[:, 0, 2] = -fx * x / z**2
    Jp[:, 1, 1] = fy / z
    Jp[:, 1, 2] = -fy * y / z**2
    return pixels, (Jp @ J3).reshape(-1, 6)


def closest_yaw(R):
    return float(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1]))


def wrap(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def gravity_pose(
    seed, T_OC, points, pixels, eyes, rig, K, max_error=3.0, min_fraction=0.75
):
    """Robust 4DoF reprojection, with positive-depth and reprojection checks.

    Roll/pitch come from same-stamp native VIO. Yaw and ALL translations are
    optimized from actual mapped corners. Neither reference position nor a
    constant-depth assumption participates in this solve.
    """
    seed = validate_transform(seed)
    T_OC = validate_transform(T_OC)
    points = np.asarray(points, float)
    pixels = np.asarray(pixels, float)
    eyes = np.asarray(eyes, int)
    if (
        points.ndim != 2
        or points.shape[1:] != (3,)
        or pixels.shape != (len(points), 2)
        or eyes.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(pixels).all()
        or not np.isin(eyes, [0, 1]).all()
    ):
        return None, {"reason": "invalid_corner_observations"}
    if len(points) < 4:
        return None, {"reason": "insufficient_decoded_corners"}
    R0 = T_OC[:3, :3]
    angle = closest_yaw(seed[:3, :3] @ R0.T)
    p = seed[:3, 3].copy()
    prepared = (
        np.array([rig[SIDES[e]][:3, :3] for e in eyes]),
        np.array([rig[SIDES[e]][:3, 3] for e in eyes]),
        np.array([K[SIDES[e]] for e in eyes]),
    )

    def evaluate(p, angle, mask, robust):
        T = np.eye(4)
        T[:3, :3] = yaw_rotation(angle) @ R0
        T[:3, 3] = p
        uv, J6 = project(T, points, eyes, rig, K, True, prepared)
        J = np.column_stack(
            (J6[:, :3], J6[:, 3:] @ (T[:3, :3].T @ np.array([0.0, 0.0, 1.0])))
        )
        residual = pixels - uv
        norm = np.linalg.norm(residual, axis=1)
        w = (
            np.minimum(1.0, max_error / np.maximum(norm, 1e-12))
            if robust
            else np.ones(len(points))
        )
        w *= mask
        cost = (
            np.sum(
                np.where(
                    norm <= max_error,
                    0.5 * norm**2,
                    max_error * (norm - 0.5 * max_error),
                )
                * mask
            )
            if robust
            else 0.5 * np.sum(norm**2 * mask)
        )
        return T, residual, J, w, cost, norm

    mask = np.ones(len(points), bool)
    try:
        for robust in (True, False):
            damping = 1e-4
            for _ in range(25):
                T, r, J, w, cost, norm = evaluate(p, angle, mask, robust)
                ww = np.repeat(w, 2)
                H = J.T @ (ww[:, None] * J)
                g = J.T @ (ww * r.ravel())
                if np.linalg.matrix_rank(H) < 4:
                    return None, {"reason": "degenerate_geometry"}
                delta = np.linalg.solve(
                    H + damping * np.diag(np.maximum(np.diag(H), 1e-9)), g
                )
                try:
                    newcost = evaluate(p + delta[:3], angle + delta[3], mask, robust)[4]
                except ValueError:
                    newcost = np.inf
                if newcost <= cost:
                    p += delta[:3]
                    angle += delta[3]
                    damping = max(1e-10, damping * 0.2)
                    if np.linalg.norm(delta) < 1e-9:
                        break
                else:
                    damping = min(1e10, damping * 10.0)
            T, r, J, w, cost, norm = evaluate(p, angle, mask, robust)
            mask = norm <= max_error
            if mask.sum() < 4 or mask.mean() < min_fraction:
                return None, {
                    "reason": "gravity_reprojection_consensus",
                    "inlier_count": int(mask.sum()),
                }
        return T, {
            "reason": "ok",
            "rms_px": float(np.sqrt(np.mean(norm[mask] ** 2))),
            "inlier_count": int(mask.sum()),
            "total_count": len(points),
            "yaw_rad": angle,
            "covariance_validated": False,
        }
    except (ValueError, np.linalg.LinAlgError):
        return None, {"reason": "invalid_gravity_solution"}


if __name__ == "__main__":
    # Synthetic unit test only. No device settings or measurements.
    rig = {side: np.eye(4) for side in SIDES}
    rig["right"][0, 3] = -0.10
    K = {side: np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]]) for side in SIDES}
    pts = np.tile(
        np.array(
            [[-0.3, -0.2, 2.0], [0.3, -0.2, 2.0], [0.3, 0.2, 2.0], [-0.3, 0.2, 2.0]]
        ),
        (2, 1),
    )
    eyes = np.repeat([0, 1], 4)
    truth = np.eye(4)
    truth[:3, :3] = yaw_rotation(0.08)
    truth[:3, 3] = [0.1, 0.2, 0.1]
    pixels = project(truth, pts, eyes, rig, K)
    pose, info = gravity_pose(np.eye(4), np.eye(4), pts, pixels, eyes, rig, K)
    np.testing.assert_allclose(pose, truth, atol=1e-7)
    print("TAL fixed-tilt synthetic reprojection test passed.")
