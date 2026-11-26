"""Generate reference values for tests/test_pose_align.py using `evo`.

This script needs `evo` (pip install evo) and is NOT run by the test suite. It reproduces the
original (pre numpy-only) behaviour of `align_poses_umeyama`: Sim(3) Umeyama alignment of an
estimated trajectory onto a reference trajectory via `evo.core.trajectory.PosePath3D.align`.

Usage:
    python tests/gen_evo_reference.py [output.npz]
"""

import sys
from pathlib import Path

import numpy as np
from evo.core.trajectory import PosePath3D

SEED = 42


def _inv(m):
    out = np.zeros_like(m)
    r = m[..., :3, :3]
    t = m[..., :3, 3]
    out[..., :3, :3] = np.swapaxes(r, -1, -2)
    out[..., :3, 3] = -(np.swapaxes(r, -1, -2) @ t[..., None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def _rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rand_poses(rng, n):
    poses = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        poses[i, :3, :3] = _rand_rot(rng)
        poses[i, :3, 3] = rng.normal(size=3)
    return poses


def main(out_path):
    rng = np.random.default_rng(SEED)
    data = {}
    # (num_poses, noise_std) cases; noise > 0 makes the alignment a true least-squares fit
    for k, (n, noise) in enumerate([(8, 0.0), (5, 0.05), (20, 0.1), (3, 0.0)]):
        pose_ref = _rand_poses(rng, n)
        rot_gt, scale_gt, trans_gt = _rand_rot(rng), rng.uniform(0.5, 3.0), rng.normal(size=3)
        pose_est = pose_ref.copy()
        for i in range(n):
            pose_est[i, :3, :3] = rot_gt @ pose_ref[i, :3, :3]
            pose_est[i, :3, 3] = scale_gt * (rot_gt @ pose_ref[i, :3, 3]) + trans_gt
        pose_est[:, :3, 3] += rng.normal(scale=noise, size=(n, 3))
        path_ref = PosePath3D(poses_se3=pose_ref.copy())
        path_est = PosePath3D(poses_se3=pose_est.copy())
        r, t, s = path_est.align(path_ref, correct_scale=True)
        data[f"case{k}_ext_ref"] = _inv(pose_ref)[:, :3]
        data[f"case{k}_ext_est"] = _inv(pose_est)[:, :3]
        data[f"case{k}_rot"] = np.asarray(r)
        data[f"case{k}_trans"] = np.asarray(t).reshape(3)
        data[f"case{k}_scale"] = np.asarray(float(s))
        data[f"case{k}_ext_aligned"] = _inv(np.stack(path_est.poses_se3))[:, :3]
    data["num_cases"] = np.asarray(4)
    np.savez(out_path, **data)
    print("saved", out_path)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "evo_ref.npz"
    )
