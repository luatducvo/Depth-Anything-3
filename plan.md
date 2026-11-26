# Plan: Dependency upgrade & package management with uv

> **Status: DONE (2026-11-26)** — TICKET-00..10 implemented; TICKET-11 (Docker) dropped; TICKET-12 (CI) and TICKET-13 (docs/release) not pursued per user decision.
>
> Branch: `chore/uv-deps` · Created: 2026-11-26

## 1. Goals & scope

- Manage packages with **uv** (`pyproject.toml` + `uv.lock`).
- The fork is consumed as a **library** by another project and must deploy on **any cloud**:
  - **Server with pre-installed dependencies** (Colab, Kaggle, DL images…): use that machine's own `pip freeze` as constraints; **never reinstall torch**.
  - **Empty server**: fresh install from `uv.lock`.
- **Upgrade only core inference + the FastAPI backend.**
- **Do not upgrade / do not modify**: `src/depth_anything_3/app/` (Gradio, keep `gradio>=5,<6`), `da3_streaming/` (keep `da3_streaming/requirements.txt`), models, configs, inference logic.

## 2. Decisions

| # | Decision |
|---|---|
| D1 | `trimesh` is part of the `backend` extra (keep the backend default `export_format="mini_npz-glb"` — option **B**) |
| D2 | `plyfile`, `moviepy`, `e3nn`, `pycolmap`, `pillow_heif`, `evo`, `open3d`, `xformers` are **not** in core/backend → optional extras |
| D3 | `app` and `backend` are declared as uv `conflicts` → resolved in separate forks, so gradio 5 does not hold back backend versions |
| D4 | Torch CUDA variant selected via extras `cpu` / `cu128` / `cu130` (only used in empty-server mode) |
| D5 | Testing includes **`.venv-baseline`** (compare against original code) (Docker step dropped by user on 2026-11-26) |
| D6 | `requires-python = ">=3.10,<3.14"`; servers default to Python 3.12 (`.python-version`); Colab GPU currently runs 3.13 |
| D7 | No hard `torch==2.11.*` pin: the lock resolves cu128 → torch 2.11.x and cu130 → latest available; the pre-installed (Colab) case covers torch 2.11 |
| D8 | No commits, pushes or tags without explicit user approval |

## 3. Target dependency layout

```toml
dependencies = [   # core
  "torch>=2.4", "torchvision>=0.19", "numpy>=1.26,<3", "einops",
  "huggingface_hub>=0.25", "safetensors", "omegaconf", "imageio",
  "opencv-python-headless", "pillow", "typer>=0.9", "requests",
]
[project.optional-dependencies]
backend  = ["fastapi>=0.110", "uvicorn>=0.29", "pydantic>=2", "trimesh"]
glb      = ["trimesh"]
gs       = ["plyfile", "moviepy>=1.0.3,<2", "e3nn", "gsplat @ git+...@0b4dddf"]
colmap   = ["pycolmap"]
app      = ["gradio>=5,<6", "pillow>=9.0", "pillow_heif", "trimesh"]   # frozen
bench    = ["open3d", "evo", "plyfile"]
xformers = ["xformers"]
cpu / cu128 / cu130 = torch + torchvision from the matching PyTorch index
[dependency-groups] dev = ["pre-commit", "pytest", "httpx"]
```

## 4. Expected versions (measured with `uv pip compile` on 2026-11-26, core + backend)

Reference freeze: `googlecolab/backend-info@aaf59a1` `pip-freeze.gpu.txt` (Ubuntu 24.04, Python 3.13.16).

| Package | Pre-installed (Colab GPU, Py 3.13) | Empty server (Py 3.12, from lock) |
|---|---|---|
| torch / torchvision | 2.11.0 / 0.26.0 (pre-installed) | cpu: 2.15.0 / 0.29.2 · cu128: 2.11.0 / 0.26.0 · cu130: 2.14.1 / 0.29.1 |
| numpy | 2.1.3 | 2.5.5 |
| huggingface-hub | 1.33.0 | 2.4.0 |
| fastapi / starlette / pydantic | 0.141.1 / 1.9.0 / 2.14.1 | 0.165.0 / 1.10.0 / 2.14.4 (`app` extra: gradio 5.50.0 → fastapi 0.163.2 / starlette 0.52.1 / pydantic 2.12.3 / huggingface-hub 1.33.0 / pillow 11.3.0) |
| uvicorn | 0.54.0 | 0.54.0 |
| opencv-python-headless | 5.0.0.93 | 5.1.0.95 |
| pillow / typer / requests | 11.3.0 / 0.27.3 / 2.32.4 | 13.0.0 / 0.29.3 / 2.34.2 |
| safetensors / omegaconf / einops / imageio | 0.8.0 / 2.4.0 / 0.8.2 / 2.38.1 | 0.8.0 / 2.4.0 / 0.8.2 / 2.38.2 |
| **Newly installed packages** | only `trimesh 5.2.2` and `addict 2.4.0` (everything else pre-installed; Colab constraints left all 75 other resolved packages unchanged) | full fresh install (backend+cu128: 79 packages on linux incl. nvidia-*; backend+cpu: 60) |

> Table updated with actual versions after TICKET-07 (2026-11-26). Lowest-direct resolves (py3.10 and py3.12): torch 2.4.0, numpy 1.26.0, fastapi 0.110.0, huggingface-hub 0.25.0, typer 0.9.0, uvicorn 0.29.0, trimesh 4.0.0, pillow 10.1.0, opencv-python-headless 4.8.0.76 (floors were added to formerly-unpinned deps, see log).

## 5. Installation after completion

**Server with pre-installed dependencies:**
```bash
pip freeze | grep -E '^[A-Za-z0-9_.-]+==' > /tmp/host-constraints.txt
uv pip install --system -c /tmp/host-constraints.txt \
  "depth-anything-3[backend] @ git+https://github.com/luatducvo/Depth-Anything-3@<tag>"
```
**Empty server:**
```bash
nvidia-smi   # driver >=580 -> cu130, >=570 -> cu128, no GPU -> cpu
uv sync --frozen --no-dev --extra backend --extra cu128
```
**The consuming project** declares `"depth-anything-3[backend] @ git+https://github.com/luatducvo/Depth-Anything-3@<tag>"` and must declare the PyTorch indexes + CUDA extras itself (the fork's uv indexes/sources are not inherited by dependents).

---

## 6. Tickets

Order: 00 → 01 → (02, 03, 04, 05 in parallel) → 06 → 07 → 08 → 09 → 10 → 12 → 13 (TICKET-11 dropped).

### TICKET-00 — Branch & .gitignore
- Create branch `chore/uv-deps` from `main`.
- Add `.venv*/` to `.gitignore` (currently missing).
- **Done when:** branch exists and `git status` stays clean after creating a `.venv`.

### TICKET-01 — Baseline: capture original-code outputs (before any code change)
- Create `.venv-baseline` (Python 3.12) from the current `main` code with the old deps (`numpy<2`) and torch 2.11 cu128; **skip** `xformers` and `open3d` (not needed for inference; avoids pulling a different torch).
- Run `da3-small` on `assets/examples/SOH` (GPU) and save `mini_npz` + `glb` as reference outputs.
- **Done when:** reference files exist and the baseline `pip freeze` is recorded.

### TICKET-02 — Lazy imports for optional exports
- `utils/export/gs.py` (`moviepy`), `utils/export/colmap.py` (`pycolmap`), `utils/gsply_helpers.py` (`plyfile`), `utils/export/glb.py` (`trimesh`): move imports inside the functions.
- Add a helper that raises a clear error when a package is missing: *"Export 'colmap' requires `depth-anything-3[colmap]`"*.
- **Done when:** `import depth_anything_3` and `from depth_anything_3.services.backend import create_app` work **without** those packages (trimesh only needed for glb export).

### TICKET-03 — Remove the `evo` dependency
- `utils/pose_align.py`: replace `evo.core.trajectory.PosePath3D` with a numpy Umeyama (Sim3) implementation.
- Add a unit test comparing against `evo` on random data (reference values produced in `.venv-baseline`).
- **Done when:** error < 1e-6 vs `evo`.

### TICKET-04 — Lazy imports in the CLI
- `cli.py:25-27`: import `start_server`, `gallery`, `run_inference` inside each command.
- **Done when:** `da3 --help` works with core only; `da3 gradio` does not require the `[backend]` fastapi.

### TICKET-05 — Explicit `torch.load`
- `utils/model_loading.py:102,131,136`: add `weights_only=True`.
- **Done when:** checkpoint loading still succeeds (confirmed in TICKET-09).

### TICKET-06 — Rewrite `pyproject.toml`
- Layout as in section 3; `dynamic = ["version"]` (drop `version = "0.0.0"`); `requires-python = ">=3.10,<3.14"`.
- `[tool.uv]`: `environments`, `conflicts` (cpu/cu128/cu130; app/backend), 3 PyTorch indexes with `explicit = true`, `[tool.uv.sources]` per extra, `no-build-isolation-package = ["gsplat"]`.
- Add `.python-version` = `3.12`; delete the root `requirements.txt` (keep `da3_streaming/requirements.txt`).
- **Done when:** `uv lock` succeeds.

### TICKET-07 — Lock & resolution checks
- `uv lock`.
- Checks: `uv lock --check`; resolve `backend+cpu`, `backend+cu128`, `backend+cu130`, `app+cu128`; `--resolution lowest-direct`; resolve against Colab constraints (Py 3.13).
- Update the section 4 table with actual versions.
- **Done when:** all commands exit 0.

### TICKET-08 — Smoke tests
- `tests/test_smoke.py`: package import, `da3 --help`, backend `/status` via `TestClient`, `mini_npz` export from a fake `Prediction`, `colmap` export without `pycolmap` → actionable error.
- **Done when:** `pytest` passes in a `backend+cpu` environment.

### TICKET-09 — Local "empty server" test (`.venv`)
- `uv sync --extra backend --extra cu130` (Py 3.12) — local GPU GTX 1650 4GB, driver 610.88.
- Run smoke tests + `da3-small` GPU inference + `mini_npz-glb` export; compare depth/conf/extrinsics with baseline (`np.allclose`, report tolerances).
- Compatibility checks: numpy 2.5, OpenCV 5.1, huggingface_hub 2.4 (`from_pretrained`), starlette 1.10 (`FileResponse`, `Header`, `Depends`).
- Failures → fix code (sub-ticket) or add an upper version bound (documented).
- **Done when:** everything passes within tolerance.

### TICKET-10 — Local "pre-installed" test (`.venv-freeze`)
- Python 3.13 venv with torch 2.11 cu130 + the relevant Colab freeze packages, then `uv pip install -c colab-constraints.txt ".[backend]"`.
- Verify uv **does not replace** torch/numpy/fastapi; only adds `trimesh`.
- Re-run the TICKET-09 test suite.
- **Done when:** passing + `uv pip install --dry-run` log proves no pre-installed package changes.

### TICKET-11 — DROPPED
- Docker support removed from scope by user decision (2026-11-26).

### TICKET-12 — CI
- `.github/workflows/deps.yml` (CPU): `uv lock --check`; `lowest-direct` resolve; resolve against `constraints/colab-gpu.txt` (Py 3.13); `uv sync --extra backend --extra cpu` + `pytest`.
- Add `constraints/colab-gpu.txt` (filtered from the Colab freeze, with source SHA noted).
- **Done when:** workflow passes on the branch (verified locally where possible until pushed).

### TICKET-13 — Docs & release
- README: "Installation" section for both modes (pre-installed / empty server) + CUDA extra selection table by driver version.
- Propose tag `v0.1.0` — **only create/push after approval**.
- **Done when:** docs reviewed.

---

## 7. Impact on the local machine during testing

- `.venv`, `.venv-freeze`, `.venv-baseline` inside the repo (~3–4GB each, gitignored).
- uv cache at `%LOCALAPPDATA%\uv\cache` (drive C) — clean with `uv cache clean`.
- `da3-small` weights in the Hugging Face cache (`~/.cache/huggingface`).
- No global pip installs, no changes to miniconda/system Python, no environment variable changes.
- Estimated total disk usage: ~20GB.

## 8. Risks

- So far verified only at version-resolution level; runtime compatibility (numpy 2, OpenCV 5, hf_hub 2.x, starlette 1.x) confirmed only after TICKET-09/10.
- 4GB local GPU only runs `da3-small`/`base`; larger models must be tested on a real server.
- The "pre-installed" test on Windows only simulates Colab versions, not real Linux.
- Colab's freeze changes over time → CI needs `constraints/colab-gpu.txt` refreshed periodically.
- `app` and `backend` cannot be installed in the same venv (due to `conflicts`); remove once the app moves to gradio 6.

## 9. Implementation log

_(filled in per ticket: status, notes, deviations)_

### TICKET-00 — done
- Branch `chore/uv-deps` created from `main`; `.venv*/` added to `.gitignore`; creating `.venv-baseline` leaves `git status` unchanged.

### TICKET-01 — done
- `.venv-baseline` (CPython 3.12.13): torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 1.26.4, opencv-python 4.11.0.86, hf_hub 2.4.0 (original code has no upper bound), fastapi 0.165.0, starlette 1.10.0, evo 1.38.1, etc. Code frozen in a git worktree of `main` (scratchpad `baseline-src`), installed editable. xformers/open3d skipped.
- Deviation: the original dependency list lacks `addict` (imported by model code); installed manually (`addict 2.4.0`) — this is why `addict` is added to core in TICKET-06.
- `DA3-SMALL` on `assets/examples/SOH` (2 images, GPU): depth (2,280,504), conf, ext (2,3,4); exported `mini_npz-glb`. Outputs, `freeze.txt` (83 lines) and `evo_ref.npz` in scratchpad `baseline/`.
- Reproducible evo reference generator: `tests/gen_evo_reference.py` (seed 42, 4 cases incl. noisy ones); copy of the result in `tests/data/evo_ref.npz`.

### TICKET-02 — done
- New `utils/optional_deps.py::require_optional(module, extra, feature)` raising "Export '<feature>' requires `depth-anything-3[<extra>]`".
- Lazy imports: `moviepy.editor` (gs_video), `plyfile` (gs_ply / `gsply_helpers`), `pycolmap` (colmap), `trimesh` (glb). `SUPPORTED_EXPORT_FORMATS` still importable. Verified with an import blocker for moviepy/pycolmap/plyfile/trimesh/evo/open3d/e3nn/gradio: `import depth_anything_3`, `services.backend.create_app`, `cli` all import; each of the 4 exports gives the actionable error.
- `e3nn` and `gsplat` were already guarded in the original code.

### TICKET-03 — done
- `utils/pose_align.py`: `evo` replaced by numpy `_umeyama_sim3` (same algorithm/conventions as `evo.core.geometry.umeyama_alignment`). `tests/test_pose_align.py` compares against `tests/data/evo_ref.npz` (tolerance 1e-6 on R, t, s and aligned extrinsics): 4/4 pass (no evo needed).
- Side fix: `np.math.pi` -> `np.pi` in the module's `__main__` demo (`np.math` is removed in numpy 2). Note: the `__main__` self-test assertion itself already fails on the original code (pre-existing, unrelated to this change).

### TICKET-04 — done
- `cli.py`: `run_inference`, `start_server`, `gallery_main` imported inside each command.
- Deviation: `services/__init__.py` eagerly imported `services.backend` (fastapi), which defeated the lazy CLI imports; it now exposes `start_server`/`create_app` through a lazy module `__getattr__` (same public API; `__all__` entries are now strings as they should be).
- `da3 --help` works with the import blocker active.

### TICKET-05 — done
- `weights_only=True` added to the 3 `torch.load` calls in `utils/model_loading.py`. Quick check: DA3-SMALL still loads and runs on GPU in `.venv-baseline` with the new source (full check in TICKET-09).

### TICKET-06 — done
- `pyproject.toml` rewritten per section 3; `dynamic = ["version"]`, `requires-python = ">=3.10,<3.14"`, `.python-version` = 3.12, root `requirements.txt` removed (`git rm`, not committed).
- `[tool.uv]`: `environments` = linux x86_64 + win32; conflicts (cpu/cu128/cu130) and (app/backend); 3 explicit PyTorch indexes; `[tool.uv.sources]` for torch and torchvision per extra; `no-build-isolation-package = ["gsplat"]`.
- Deviations/judgment calls: (1) added core deps `addict`, `matplotlib`, `scipy`, `tqdm` — imported by core code but undeclared in the original (addict is not installed transitively); (2) added lower bounds to formerly unpinned direct deps (einops>=0.7, safetensors>=0.4, omegaconf>=2.3, addict>=2.4, imageio>=2.31, matplotlib>=3.8, scipy>=1.11.2, tqdm>=4.66, opencv-python-headless>=4.8, pillow>=10.1, requests>=2.28, trimesh>=4.0) because `--resolution lowest-direct` otherwise picked e.g. imageio 0.2.1 (unbuildable); (3) `bench` extra also has `scikit-learn` (imported by bench/dtu.py); (4) `[[tool.uv.dependency-metadata]]` for gsplat (version 1.5.2, deps from its setup.py) because `uv lock` could not build the git source without torch/setuptools. Environments exclude macOS.
- `uv lock`: exit 0, 268 packages.

### TICKET-07 — done
- `uv lock --check` exit 0. Linux resolves (`uv pip compile --python-platform x86_64-manylinux_2_28 --python-version 3.12`) exit 0: backend+cpu (torch 2.15.0+cpu), backend+cu128 (2.11.0+cu128), backend+cu130 (2.14.1+cu130), app+cu128 (gradio 5.50.0, torch 2.11.0+cu128). `uv sync --locked --dry-run --extra backend --extra app` is correctly rejected by the declared conflicts.
- `--resolution lowest-direct` backend: py3.12 and py3.10 exit 0.
- Colab constraints (py3.13, backend): exit 0, 77 packages, only `trimesh 5.2.2` and `addict 2.4.0` not pre-installed; no pre-installed version changed. Section 4 table updated.

### TICKET-08 — done
- `tests/test_smoke.py` (import, `da3 --help`, `/status` via TestClient with lazy model, `mini_npz` export from fake Prediction, colmap export without pycolmap). `.venv` created with `uv sync --extra backend --extra cpu --group dev`; `pytest tests`: 9 passed (4 pose_align + 5 smoke) in ~53 s.

### TICKET-09 — done
- `uv sync --extra backend --extra cu130 --group dev` (exit 0): torch 2.14.1+cu130, torchvision 0.29.1+cu130, `torch.cuda.is_available()` True (GTX 1650 Max-Q); numpy 2.5.5, opencv-python-headless 5.1.0.95, huggingface_hub 2.4.0, starlette 1.10.0, fastapi 0.165.0. `pytest tests`: 9 passed.
- New `scripts/compare_with_baseline.py` (DA3-SMALL, SOH, `mini_npz-glb`; `np.allclose` rtol=atol=1e-3, conf atol 1.1e-2 because the export quantizes conf to 0.01). Results vs baseline (torch 2.11 cu128, numpy 1.26): depth max_abs 5.2e-6 / max_rel 2.2e-6; conf max_abs 1.0e-2 (2 of 282240 elements flip one 0.01 rounding step); extrinsics max_abs 1.9e-9; intrinsics 0; GLB loads with the same vertex count (129654). PASS.
- Same script with the NEW code inside `.venv-baseline` (torch 2.11 cu128, numpy 1.26): bit-identical (all max diffs 0) -> the code changes (tickets 02-06) do not alter results; the tiny diffs above come from the torch/numpy upgrade only.
- Backend e2e (`da3 backend --model-dir depth-anything/DA3-SMALL --gallery-dir gallery_e2e`, cwd = scratchpad): `/status` 200, POST `/inference` (default `mini_npz-glb`) -> task completed in 3.2 s; outputs (results.npz, scene.glb, scene.jpg, depth_vis) present; server npz matches baseline as above; `/gallery/.../scene.glb` (FileResponse), `/dashboard`, `/gallery/`, `/tasks`, `/gpu-memory` all 200. No numpy 2 / OpenCV 5 / hf_hub 2 / starlette 1 errors; only pre-existing warnings (OmegaConf `register_new_resolver` deprecation, `torch.jit.script` deprecation, gsplat missing notice, HF unauthenticated notice).
- Notes (no code change): (1) `da3 backend` default model is the 1.1B nested GIANT, which does not fit 4 GB: pass `--model-dir`. (2) `export_dir` in requests is resolved relative to the server's CWD and must be inside the gallery dir. (3) On Windows with stdout redirected to a file, the CLI banner emoji raises UnicodeEncodeError (cp1252) — pre-existing, worked around with PYTHONIOENCODING=utf-8 for that command.

### TICKET-10 — done
- `.venv-freeze`: Python 3.13.15 (the system install uv found; Colab has 3.13.16), torch 2.11.0+cu130 / torchvision 0.26.0+cu130 from the PyTorch cu130 index, plus 57 Colab-pinned packages at exact versions (numpy 2.1.3, fastapi 0.141.1, starlette 1.9.0, pydantic 2.14.1, huggingface_hub 1.33.0, opencv-python-headless 5.0.0.93, pillow 11.3.0, typer 0.27.3, moviepy 1.0.3, scipy, matplotlib, pytest, httpx, ...). Torch was installed with `-c` on the pins so its deps (sympy, networkx, jinja2...) kept the Colab versions; the one drift is setuptools 78.1.0 (torch requires <82, Colab has 80.10.2... installed 78.1.0 by the resolver).
- Constraints = `uv pip freeze` of that venv (66 lines, incl. `torch==2.11.0+cu130`). `uv pip install -c <freeze> --dry-run ".[backend]"`: exit 0, "Would install 3 packages": addict 2.4.0, trimesh 5.2.2, depth-anything-3 itself; nothing replaced/upgraded. Log saved in the scratchpad (`freeze-dryrun.txt`). The real install produced the identical result and a `pip freeze` diff shows only those 3 additions.
- In `.venv-freeze`: `torch.cuda.is_available()` True; `pytest tests` 9 passed (only a StarletteDeprecationWarning suggesting `httpx2` for TestClient); comparison script PASS (depth max_abs 1.3e-5, conf 1.0e-2 quantization step, extrinsics 1.9e-9, intrinsics 0; same GLB vertex count); backend e2e (`/status`, POST `/inference`, task completed in 2.7 s) OK, no errors in server log.

### TICKET-11 — dropped
- User decided Docker is not needed; `docker/` and `.dockerignore` removed, test image/containers/builder deleted, local caches cleaned (2026-11-26).

### TICKET-12, TICKET-13 — not pursued
- User decided CI and README/release work are not needed for now (2026-11-26).
