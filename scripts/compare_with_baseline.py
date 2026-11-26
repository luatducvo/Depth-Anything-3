"""Compare DA3 inference outputs against a reference `results.npz` (mini_npz export).

Runs DA3-SMALL on assets/examples/SOH (2 images) with the same settings used to produce the
reference, then compares depth / conf / extrinsics / intrinsics with np.allclose and prints
the max absolute / relative differences.

Usage:
    python scripts/compare_with_baseline.py --baseline <ref>/results.npz [--device cuda]
        [--model depth-anything/DA3-SMALL] [--out <dir>] [--rtol 1e-3 --atol 1e-3]

Exit code 0 when every compared array is within tolerance, 1 otherwise.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES = [ROOT / "assets/examples/SOH/000.png", ROOT / "assets/examples/SOH/010.png"]
KEYS = ["depth", "conf", "extrinsics", "intrinsics"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="reference results.npz")
    ap.add_argument("--model", default="depth-anything/DA3-SMALL")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="export dir (default: temp dir)")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--atol", type=float, default=1e-3)
    args = ap.parse_args()

    import torch

    from depth_anything_3.api import DepthAnything3

    out = args.out or tempfile.mkdtemp(prefix="da3_cmp_")
    os.makedirs(out, exist_ok=True)
    print(f"python {sys.version.split()[0]} torch {torch.__version__} numpy {np.__version__}")

    model = DepthAnything3.from_pretrained(args.model).to(args.device).eval()
    pred = model.inference(
        [str(p) for p in IMAGES], export_dir=out, export_format="mini_npz-glb"
    )
    new = np.load(Path(out) / "exports" / "mini_npz" / "results.npz")
    ref = np.load(args.baseline)
    print("reference keys:", ref.files)
    print("new keys:      ", new.files)
    print(f"depth {pred.depth.shape}; tolerances rtol={args.rtol} atol={args.atol}")

    ok = True
    for k in KEYS:
        if k not in ref.files or k not in new.files:
            print(f"{k:12s} MISSING (ref={k in ref.files}, new={k in new.files})")
            ok = False
            continue
        a, b = np.asarray(ref[k], dtype=np.float64), np.asarray(new[k], dtype=np.float64)
        if a.shape != b.shape:
            print(f"{k:12s} SHAPE MISMATCH {a.shape} vs {b.shape}")
            ok = False
            continue
        abs_d = np.abs(a - b)
        rel_d = abs_d / np.maximum(np.abs(a), 1e-12)
        # conf is quantized to 0.01 by the mini_npz export, so a single rounding flip is 0.01
        atol = max(args.atol, 1.1e-2) if k == "conf" else args.atol
        close = np.allclose(a, b, rtol=args.rtol, atol=atol)
        ok &= close
        print(
            f"{k:12s} max_abs={abs_d.max():.3e} max_rel={rel_d.max():.3e} "
            f"mean_abs={abs_d.mean():.3e} allclose={close}"
        )
    ref_glb = Path(args.baseline).parents[2] / "scene.glb"
    new_glb = Path(out) / "scene.glb"
    if new_glb.exists():
        import trimesh

        def _n(p):
            return sum(
                len(g.vertices) for g in trimesh.load(str(p), force="scene").geometry.values()
            )

        msg = f"scene.glb loads, vertices={_n(new_glb)}"
        if ref_glb.exists():
            msg += f" (reference: {_n(ref_glb)})"
        print(msg)
    else:
        print("scene.glb MISSING")
        ok = False
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
