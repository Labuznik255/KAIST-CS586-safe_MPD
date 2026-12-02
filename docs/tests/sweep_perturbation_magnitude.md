# `tests/sweep_perturbation_magnitude.py`

**Source file:** [tests/sweep_perturbation_magnitude.py](../../tests/sweep_perturbation_magnitude.py)

## Overview
Standalone perturbation-magnitude sweep evaluator and publication-quality plotting suite comparing `baseline` (open-loop unshielded Safe-MPD), `baseline_tvlqr` (unshielded Safe-MPD trajectory tracked with closed-loop TV-LQR, no tubes or NMPC shield), `tube_only` (open-loop tube-tightened Safe-MPD), `rmps_no_replan`, and `rmps_replan` (Tube-Safe MPD + closed-loop TV-LQR tracking + online NMPC shield + replanning) across dimensionless perturbation scale factors $\alpha$ on `AccTractorTrailer2d` for Perturbation Levels 1, 2, and 3.

By default (`--env-mode parking`), the sweep runs on the **parking lot backing-into-a-parking-space environment** (`Env(case="parking")` in [mbd/envs/env.py](../../mbd/envs/env.py)) from **varied collision-free & jackknife-free initial poses** sampled per seed using the same distribution as [tests/stat_mbd.py](../../tests/stat_mbd.py).

---

## Default Scenario & Multi-Pose Initialization
- **Parking Environment (`--env-mode parking`, default)**:
  - Uses `Env(width=32.0, height=32.0, case="parking")` with all non-target stalls occupied (including rightmost column `[8, 16]` plus symmetric outer parking-row side barriers at `x = +/-15 m, y in [-13.5, +1.5]` via `_build_sweep_parking_env_config()`) so target bay `[3, 11]` is the unique open parking slot while the upper aisle (`y > +1.5`) remains unobstructed, plus top/bottom walls (`y = +15 m`, `y = -14 m`).
  - **Backing-in maneuver**: `motion_preference=-1` and goal pose centered inside target bay `[3, 11]` at `(-5.25, -3.5, +pi/2, +pi/2)` (`get_parking_backing_goal`), which leaves ~1.25 m clearance from both side obstacles and the bottom wall.
- **Varied Initial Poses (`sample_parking_initial_poses`)**:
  - Supports four modes via `--pose-mode`:
    - `free` (default): Uniform sampling over the **entire** free upper parking-lot driving aisle (`px ~ U(-14.0, 14.0)`, `py ~ U(2.8, 13.5)`), 50/50 horizontal aisle directions (`0 +/- 30 deg` or `180 +/- 30 deg`), `theta2 = theta1 + U(-18 deg, 18 deg)`, verifying all tractor & trailer corners lie strictly inside the lot.
    - `free_360`: Uniform sampling over the entire free upper parking lot with full 360° uniform heading (`theta1 ~ U(-pi, pi)`) and full-rig boundary checks.
    - `backing`: Broadened uniform sampling across the entire free left/right upper aisle (`px ~ U(-14.0, 14.0)`, `py ~ U(2.8, 13.5)`), oriented away from target bay `[3, 11]` (`±20 deg`) so reversing naturally directs the trailer into the target slot.
    - `stat_mbd`: Legacy unfiltered `tests/stat_mbd.py` distribution (`dx ~ U(-12, 12)`, `dy ~ U(2, 7)`).
  - Rejects candidates with obstacle collisions, hitch-angle violations, out-of-bounds states, or initial clearance `< 0.25 m`.
  - Each pose index `s_idx` is strictly paired across all `(level, alpha, variant)` evaluations for fair variance-reduced comparison.
  - Pass `--fixed-init` for a single fixed parking pose (`dx=8.0, dy=5.0, theta1=0, theta2=0`) or `--env-mode navigation` for the legacy custom navigation map.
- **Opt-In Terminal Heading Alignment (`--terminal-heading-weight`)**:
  - Defaults to `0.0` (legacy position-only `get_terminal_reward`).
  - Setting `--terminal-heading-weight` $> 0$ (e.g., `0.6`–`0.8`) enables proximity-gated smooth heading alignment $r_{\text{pos}} \cdot (1 - w_h (1 - r_{\text{hdg}}))$ in `TractorTrailer2d.get_terminal_reward`, strongly penalizing 180° nose-first entry without creating far-from-goal local minima.
  - Every episode also logs `final_heading_error_deg` and `in_slot_any_heading` (and summary `in_slot_any_heading_pct` / `mean_final_heading_error_deg`) to separate nose-first slot entry from heading-aligned `goal_reached`.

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
- **`plot_sweep_trajectories_overview(env_ref, trajectories_by_key, level, scales, variants, out_path, scenario_label=...)`**: Saves `all_trajectories_overview_level{L}.png` showing a `(len(scales) x len(variants))` map grid overlaying all seeds' trajectories color-coded by episode outcome / failure type (matching `tests/test_robust_rmps.py`).
- **`generate_all_plots(payload, out_dir)`**: Generates both summary figures directly from a computed or loaded `sweep_results.json` payload.

---

## Opt-In Discounted Uncertainty Cone
When `--discounted-cone` is enabled (`enable_discounted_cone=True`), uncertainty tube margins decay exponentially along the lookahead horizon via:
$$d(k) = \max\left(d_{\min},\; \gamma^k\right), \quad \gamma \in (0, 1]\; (\text{or } \gamma = e^{-\lambda})$$
- **Safe-MPD diffusion rollout (`k = 0..H-1`)**: Step `k = 0` keeps 100% full conservative margins (`d(0) = 1.0`), while deeper steps smoothly shrink `r_tube` and `b_hitch` so maneuvers into tight parking bays remain feasible.
- **Online NMPC backup (`j = 1..T_bak`)**: Immediate step `j = 1` keeps 100% full margin (`d(1) = 1.0`), while deeper backup steps scale by $\max(d_{\min}, \gamma^{j-1})$.

---

## Plan Caching & Fairness
- `baseline` plans (`enable_robust_shielding=False`) are precomputed once per `(seed, init_pose)` across all levels and scales.
- Tube/RMPS variants (`enable_robust_shielding=True`) always run dedicated robust diffusion plans (including at $\alpha=0.0$, cached once as `robust_zero_plans` across Levels 1–3) so they never inherit legacy unshielded `baseline` plans.

---

## CLI Options (`main()`)
- `--env-mode {parking,navigation}` (default `parking`)
- `--pose-mode {free,free_360,backing,stat_mbd}` (default `free`): Uniform full free parking-lot aisle (`free`), uniform full aisle + 360° heading (`free_360`), broadened full-aisle backing-in (`backing`), or legacy `stat_mbd.py` (`stat_mbd`)
- `--terminal-heading-weight` (default `0.0`): Opt-in heading alignment weight in `get_terminal_reward` (e.g., `0.8` to suppress nose-first entry)
- `--terminal-velocity-weight` (default `0.15`): Proximity-gated terminal speed damping weight in `AccTractorTrailer2d.get_terminal_reward` (`0.0` disables)
- `--pose-seed` (default `42`, or random when `--random-seeds` is passed): RNG seed for sampling varied parking initial poses
- `--fixed-init`: Disable multi-pose sampling and evaluate a single fixed initial pose
- `--pos-tol` (default `2.0`), `--ang-tol` (default `0.75`), `--v-tol` (default `0.75`): Goal-reached tolerances passed to `run_rmps_episode`
- `--scales` (default `0.0 0.2 0.4 0.6 0.8 1.0`)
- `--levels` (default `1 2 3`)
- `--variants` (default `baseline rmps_replan`)
- `--num-seeds` (default `5`) / `--seed-list` (explicit seed override) / `--random-seeds` (draw fresh random planner/episode seeds and random `--pose-seed` from OS entropy each run; the generated seeds are printed and saved in `sweep_results.json` metadata for later reproduction)
- `--Nsample` (default `800`), `--Ndiffuse` (default `25`), `--horizon` (default `65`), `--dt` (default `0.25`)
- `--max-steps` (default `150`), `--max-replans` (default `5`)
- `--tube-mode {calibrate,scale}` (default `calibrate`), `--tube-N-mc` (default `1000`), `--recalibrate`
- `--discounted-cone`: Enable opt-in exponentially discounted uncertainty cone along rollout & NMPC horizons
- `--cone-gamma` (default `0.92`), `--cone-lambda` (optional continuous decay rate $\lambda \ge 0$, overrides `--cone-gamma` via $\gamma = e^{-\lambda}$), `--cone-min-scale` (default `0.0`, lower floor $d_{\min}$)
- `--save-episodes {all,per_level,sample,none}` (default `all`): Saves individual `render.py`-compatible trajectories (`episodes/level<L>/scale_<alpha>/<variant>/seed_<S>/` containing `.npy` files, `env_metadata.json`, and `rmps_diagnostics.png`), matching `tests/test_robust_rmps.py`
- `--no-episode-plots`: Skip per-episode `rmps_diagnostics.png` generation while still saving `.npy`, `env_metadata.json`, and overview PNGs
- `--out-dir` (default `results/perturbation_sweep`)
- `--plot-only <path/to/sweep_results.json>`: Regenerates all 6 summary figure files (`.png`, `.pdf`, `.svg`) from saved results without re-running simulations.

Outputs saved to `--out-dir`: `sweep_results.json` (including `initial_poses`, discounted-cone metadata, and per-episode `saved_dir`), `sweep_summary.csv`, `perturbation_sweep_main.{png,pdf,svg}`, `safety_vs_success_tradeoff.{png,pdf,svg}`, `all_trajectories_overview_level<L>.png`, and per-episode `render.py` folders under `episodes/`.
