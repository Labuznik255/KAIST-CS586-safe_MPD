# `tests/sweep_perturbation_magnitude.py`

**Source file:** [tests/sweep_perturbation_magnitude.py](../../tests/sweep_perturbation_magnitude.py)

## Overview
Standalone perturbation-magnitude sweep evaluator and publication-quality plotting suite comparing `baseline` (unshielded Safe-MPD) vs. `rmps_replan` (Tube-Safe MPD + closed-loop TV-LQR tracking + online NMPC shield + replanning) — and optionally `tube_only` and `rmps_no_replan` — across dimensionless perturbation scale factors $\alpha$ on `AccTractorTrailer2d` for Perturbation Levels 1, 2, and 3.

By default (`--env-mode parking`), the sweep runs on the **parking lot backing-into-a-parking-space environment** (`Env(case="parking")` in [mbd/envs/env.py](../../mbd/envs/env.py)) from **varied collision-free & jackknife-free initial poses** sampled per seed using the same distribution as [tests/stat_mbd.py](../../tests/stat_mbd.py).

---

## Default Scenario & Multi-Pose Initialization
- **Parking Environment (`--env-mode parking`, default)**:
  - Uses `Env(width=32.0, height=32.0, case="parking")` with 12 occupied parking stalls (circular obstacles) and top/bottom parking lot walls (`y = +15 m`, `y = -14 m`).
  - **Backing-in maneuver**: `motion_preference=-1` and goal pose centered inside target bay `[3, 11]` at `(-5.25, -3.5, +pi/2, +pi/2)` (`get_parking_backing_goal`), which leaves ~1.25 m clearance from both side obstacles and the bottom wall.
- **Varied Initial Poses (`sample_parking_initial_poses`)**:
  - Samples one valid `InitialPoseConfig` per seed index following `tests/stat_mbd.py`:
    - `dx ~ Uniform(-12.0, 12.0)` m relative to target parking bay center
    - `dy ~ Uniform(2.0, 7.0)` m above the parking bay entrance line
    - `theta1 ~ Uniform(-pi/10, pi/10)` (50%) or `Uniform(pi - pi/10, pi + pi/10)` (50%)
    - `theta2 = theta1 + Uniform(-pi/10, pi/10)`
  - Rejects candidates with obstacle collisions, hitch-angle violations, out-of-bounds states, or initial clearance `< 0.25 m`.
  - Each pose index `s_idx` is strictly paired across all `(level, alpha, variant)` evaluations for fair variance-reduced comparison.
  - Pass `--fixed-init` for a single fixed parking pose (`dx=8.0, dy=5.0, theta1=0, theta2=0`) or `--env-mode navigation` for the legacy custom navigation map.

---

## Perturbation Scaling (`scaled_perturbation_params`)
- **$\alpha = 0.0$**: Maps to nominal Level 0 (`effective_level = 0`, zero noise/uncertainty, zero tube margins).
- **Level 1**: `control_noise_std = (0.05 * alpha, 0.05 * alpha)`.
- **Level 2**: `param_uncertainty_std = 0.10 * alpha`.
- **Level 3**: `control_noise_std = (0.05 * alpha, 0.05 * alpha)` and `state_disturbance_scale = 0.05 * alpha` (`non_gaussian_dist="student_t"`, `non_gaussian_df=2.5`).

---

## Key Functions

- **`InitialPoseConfig` & `sample_parking_initial_poses(num_poses, pose_seed=42, dt=0.25, H=50, min_clearance=0.25)`**: Samples and validates diverse parking-aisle initial poses following `tests/stat_mbd.py`.
- **`get_parking_backing_goal(env_config)`**: Computes the verified collision-free backing-in goal pose inside target bay `[3, 11]`.
- **`build_scaled_benchmark_env(level, scale, perturbation_seed, dt=0.25, H=50, enable_robust_shielding=False, r_tube=0.0, b_hitch=0.0, env_mode="parking", init_pose=None)`**: Builds either the default parking lot backing-in environment or the legacy navigation obstacle environment with scaled perturbations.
- **`ensure_scaled_tubes(levels, scales, dt, tube_dir, tube_mode="calibrate", n_mc=1000, recalibrate=False)`**:
  - `tube_mode="calibrate"` (default): Runs `calibrate_tubes(...)` per `(level, alpha)` and caches `.npz` archives in `results/tubes/acc_tt2d_level{L}_scale{tag}.npz` (reusing `level0` at $\alpha=0$ and `level{L}` at $\alpha=1$).
  - `tube_mode="scale"`: Linearly scales the $\alpha=1.0$ tube margins by $\alpha$.
- **`plot_perturbation_sweep_main(summary_rows, levels, scales, variants, out_dir, scenario_label=...)`**: Generates `perturbation_sweep_main.{png,pdf,svg}` (300 DPI PNG + vector PDF/SVG) as a $3 \times |\text{levels}|$ grid:
  - **Row 1**: Safe Success Rate (%) vs. $\alpha$ with $\pm 1\,\text{SE}$ shaded bands.
  - **Row 2**: Collision Rate (%) (solid) and Hitch Violation Rate (%) (dashed) vs. $\alpha$.
  - **Row 3**: Mean Minimum Clearance [m] (left axis, with `0.0 m` collision threshold) & NMPC Intervention Rate (%) (right axis bars).
- **`plot_safety_vs_success_tradeoff(summary_rows, levels, scales, variants, out_dir, scenario_label=...)`**: Generates `safety_vs_success_tradeoff.{png,pdf,svg}` plotting Collision Rate (%) vs. Safe Success Rate (%) parameterized by $\alpha$ with directional arrows, coinciding-point label merging, and the ideal `(0%, 100%)` target marker.
- **`generate_all_plots(payload, out_dir)`**: Generates both figures directly from a computed or loaded `sweep_results.json` payload.

---

## Plan Caching & Fairness
- `baseline` plans (`enable_robust_shielding=False`) are precomputed once per `(seed, init_pose)` across all levels and scales.
- Tube/RMPS variants (`enable_robust_shielding=True`) always run dedicated robust diffusion plans (including at $\alpha=0.0$, cached once as `robust_zero_plans` across Levels 1–3) so they never inherit legacy unshielded `baseline` plans.

---

## CLI Options (`main()`)
- `--env-mode {parking,navigation}` (default `parking`)
- `--pose-seed` (default `42`, or random when `--random-seeds` is passed): RNG seed for sampling varied parking initial poses
- `--fixed-init`: Disable multi-pose sampling and evaluate a single fixed initial pose
- `--pos-tol` (default `2.0`), `--ang-tol` (default `0.75`): Goal-reached tolerances passed to `run_rmps_episode`
- `--scales` (default `0.0 0.2 0.4 0.6 0.8 1.0`)
- `--levels` (default `1 2 3`)
- `--variants` (default `baseline rmps_replan`)
- `--num-seeds` (default `5`) / `--seed-list` (explicit seed override) / `--random-seeds` (draw fresh random planner/episode seeds and random `--pose-seed` from OS entropy each run; the generated seeds are printed and saved in `sweep_results.json` metadata for later reproduction)
- `--Nsample` (default `800`), `--Ndiffuse` (default `25`), `--horizon` (default `50`), `--dt` (default `0.25`)
- `--max-steps` (default `150`), `--max-replans` (default `5`)
- `--tube-mode {calibrate,scale}` (default `calibrate`), `--tube-N-mc` (default `1000`), `--recalibrate`
- `--out-dir` (default `results/perturbation_sweep`)
- `--plot-only <path/to/sweep_results.json>`: Regenerates all 6 figure files (`.png`, `.pdf`, `.svg`) from saved results without re-running simulations.

Outputs saved to `--out-dir`: `sweep_results.json` (including `initial_poses` metadata and per-episode `init_pose`), `sweep_summary.csv`, `perturbation_sweep_main.{png,pdf,svg}`, and `safety_vs_success_tradeoff.{png,pdf,svg}`.
