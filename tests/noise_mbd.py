"""
Noise-Robustness Evaluation for MBD Planner
===========================================

Sweeps a grid of noise levels and measures the planner's success rate at each point:

- control noise sigma_u (``env.control_noise_std``): ``u_applied = clip(u + sigma_u * N(0, I), -1, 1)``
  in normalized action units.
- state noise sigma_x (``env.state_noise_std``): ``x_next = f(x, u_applied) + sigma_x * N(0, I)``,
  added to the state returned by the real step (same std on every state entry: m and rad).

Diffusion plans with the noise-free model (``env.step_model``). The executed trajectory,
which is what gets scored, uses the noisy real step (``env.step``).

Every (sigma_u, sigma_x) point uses the SAME initial conditions and per-trial seeds, so
differences between points come from the noise levels and not from different trial draws.

Trial setup (obstacles, parking layout, initial-condition sampling) and per-trial
evaluation are reused from ``stat_mbd.py``. Edit them there.

Usage:
    python tests/noise_mbd.py                                   # default grid (CONTROL_SIGMAS x STATE_SIGMAS)
    python tests/noise_mbd.py --control-range 0 0.8 9 --state-range 0 0.05 6   # np.linspace(start, stop, num)
    python tests/noise_mbd.py --control-sigmas 0 0.2 0.4 --state-sigmas 0 0.05 --trials 50
    python tests/noise_mbd.py --control-sigmas 0 0.1 0.2 0.4 --state-sigmas 0   # control only
    python tests/noise_mbd.py --control-sigmas 0 --state-sigmas 0 0.01 0.02 0.05 # state only
    python tests/noise_mbd.py --plot-only noise_results/noise_sweep.json
"""

import os
import sys
import json
import time
import argparse
import logging
from dataclasses import dataclass, asdict, replace
from typing import List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt

# Make both the repo root (for `mbd`) and this tests/ folder (for `stat_mbd`) importable
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_TESTS_DIR, '..'))
sys.path.insert(0, _TESTS_DIR)

from mbd.planners.mbd_planner import MBDConfig, run_diffusion, clear_jit_cache
from stat_mbd import (
    sample_initial_conditions,
    create_trial_environment,
    evaluate_trial_result,
)


# ---- Noise levels to loop over (edit here) --------------------------------------
# Control noise std, normalized action units (actions live in [-1, 1])
CONTROL_SIGMAS = [0.0] # np.linspace(0.0, 0.6, 7)    # 0, 0.1, ..., 0.6
# State noise std, state units (m for positions, rad for angles); accumulates over steps
STATE_SIGMAS = np.linspace(0.0, 0.05, 6)     # 0, 0.01, ..., 0.05


def make_sigmas(start: float, stop: float, num: int) -> List[float]:
    """np.linspace levels, rounded so labels/keys don't carry float artifacts (0.30000000000000004)."""
    return [round(float(v), 6) for v in np.linspace(start, stop, int(num))]


@dataclass
class NoiseLevelResult:
    """Aggregate results for one (control sigma, state sigma) point."""
    control_sigma: float
    state_sigma: float
    num_trials: int
    successful_trials: int
    success_rate: float
    ci_low: float           # Wilson 95% interval on success rate
    ci_high: float
    collision_rate: float
    jackknife_rate: float
    avg_position_error: float  # over all trials (successful or not)
    avg_pure_diffusion_time: float


def wilson_interval(successes: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion (well-behaved near 0 and 1)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def evaluate_noise_level(config: MBDConfig,
                         control_sigma: float,
                         state_sigma: float,
                         trial_configs,
                         seed: int = 42,
                         goal_position_threshold: float = 4.0,
                         verbose: bool = True) -> NoiseLevelResult:
    """Run every trial at one (control sigma, state sigma) point and aggregate the results."""
    # The planner caches one compiled env.step per env type, and that compiled function
    # reads the noise stds as constants. Clear the cache so this point compiles
    # against an env that has these sigmas.
    clear_jit_cache()

    n = len(trial_configs)
    successes, collisions, jackknifes = 0, 0, 0
    pos_errors, diff_times = [], []
    tag = f"σu={control_sigma:.3f} σx={state_sigma:.3f}"

    for i, tc in enumerate(trial_configs):
        env = create_trial_environment(config, tc)
        # Set before env.step is compiled for this env object (self is static in jit)
        env.control_noise_std = float(control_sigma)
        env.state_noise_std = float(state_sigma)

        # Same seed per trial at every noise point (common random numbers)
        trial_cfg = replace(config, seed=seed + i)
        _, _, trajectory_states, timing_info = run_diffusion(args=trial_cfg, env=env)

        res = evaluate_trial_result(trajectory_states, env, goal_position_threshold)
        successes += int(res['success'])
        collisions += int(res['collision'])
        jackknifes += int(res['jackknife'])
        pos_errors.append(res['position_error'])
        diff_times.append(timing_info['pure_diffusion_time'])

        if verbose:
            status = "SUCCESS" if res['success'] else "FAILED "
            print(f"  [{tag}] trial {i+1:3d}/{n}: {status} | "
                  f"pos err {res['position_error']:6.2f} | "
                  f"collision {res['collision']!s:5} | jackknife {res['jackknife']!s:5}")

    lo, hi = wilson_interval(successes, n)
    return NoiseLevelResult(
        control_sigma=float(control_sigma),
        state_sigma=float(state_sigma),
        num_trials=n,
        successful_trials=successes,
        success_rate=successes / n if n else 0.0,
        ci_low=lo,
        ci_high=hi,
        collision_rate=collisions / n if n else 0.0,
        jackknife_rate=jackknifes / n if n else 0.0,
        avg_position_error=float(np.mean(pos_errors)) if pos_errors else float('nan'),
        avg_pure_diffusion_time=float(np.mean(diff_times)) if diff_times else 0.0,
    )


def run_noise_sweep(config: MBDConfig,
                    control_sigmas: Sequence[float],
                    state_sigmas: Sequence[float] = (0.0,),
                    num_trials: int = 20,
                    seed: int = 42,
                    goal_position_threshold: float = 4.0,
                    verbose: bool = True) -> List[NoiseLevelResult]:
    """Evaluate the success rate on the full control x state sigma grid, same trials everywhere."""
    trial_configs = sample_initial_conditions(num_trials, seed)
    grid = [(cs, ss) for ss in state_sigmas for cs in control_sigmas]
    results = []
    for k, (cs, ss) in enumerate(grid):
        if verbose:
            print(f"\n=== [{k+1}/{len(grid)}] control σ = {cs:.3f}, state σ = {ss:.3f} "
                  f"({len(trial_configs)} trials) ===")
        t0 = time.time()
        r = evaluate_noise_level(config, cs, ss, trial_configs, seed,
                                 goal_position_threshold, verbose)
        results.append(r)
        if verbose:
            print(f"  -> success {r.success_rate:.1%} "
                  f"[95% CI {r.ci_low:.1%}-{r.ci_high:.1%}] | "
                  f"collision {r.collision_rate:.1%} | jackknife {r.jackknife_rate:.1%} | "
                  f"{time.time() - t0:.1f}s")
    return results


def save_results(results: List[NoiseLevelResult], out_dir: str, config: Optional[MBDConfig] = None) -> str:
    """Save sweep results as JSON (for --plot-only) and CSV. Returns the JSON path."""
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "noise_sweep.json")
    payload = {"results": [asdict(r) for r in results]}
    if config is not None:
        payload["config"] = {k: v for k, v in asdict(config).items()
                             if isinstance(v, (int, float, str, bool, type(None)))}
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    csv_path = os.path.join(out_dir, "noise_sweep.csv")
    fields = list(asdict(results[0]).keys()) if results else []
    with open(csv_path, "w") as f:
        f.write(",".join(fields) + "\n")
        for r in results:
            d = asdict(r)
            f.write(",".join(str(d[k]) for k in fields) + "\n")
    return json_path


def load_results(json_path: str) -> List[NoiseLevelResult]:
    with open(json_path) as f:
        payload = json.load(f)
    return [NoiseLevelResult(**d) for d in payload["results"]]


# Categorical slots in fixed order (one per line), then text/grid inks
_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
_TEXT_1, _TEXT_2, _GRID = "#191919", "#666666", "#e6e6e6"


def plot_success_vs_sigma(results: List[NoiseLevelResult],
                          x: str = "control",
                          save_path: Optional[str] = "noise_success_rate.png",
                          show: bool = False,
                          title: Optional[str] = None):
    """
    Plot success rate against one noise sigma, with one line per level of the other sigma.

    Args:
        x: "control" (x-axis = control sigma, lines = state sigma levels) or
           "state" (x-axis = state sigma, lines = control sigma levels).

    With a single line the Wilson 95% interval is shaded. With several lines the bands
    would overlap, so they are left out (the CI is in the CSV/JSON and the printed table).

    Returns the matplotlib Figure. Saves a .png, plus an .svg next to it, if save_path is given.
    """
    assert x in ("control", "state")
    xk, gk = ("control_sigma", "state_sigma") if x == "control" else ("state_sigma", "control_sigma")
    x_label = ("Control noise σ (normalized action units)" if x == "control"
               else "State noise σ (m / rad)")
    g_name = "state σ" if x == "control" else "control σ"
    title = title or f"Success rate vs {x} noise"

    groups = sorted({getattr(r, gk) for r in results})
    if len(groups) > len(_SERIES):
        print(f"Warning: {len(groups)} lines but only {len(_SERIES)} colors; "
              f"plotting the first {len(_SERIES)} {g_name} levels")
        groups = groups[:len(_SERIES)]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    all_x = set()
    for color, g in zip(_SERIES, groups):
        rs = sorted([r for r in results if getattr(r, gk) == g], key=lambda r: getattr(r, xk))
        xs = np.array([getattr(r, xk) for r in rs])
        rate = np.array([r.success_rate for r in rs]) * 100
        all_x.update(xs.tolist())
        label = f"{g_name} = {g:g}"
        if len(groups) == 1:
            lo = np.array([r.ci_low for r in rs]) * 100
            hi = np.array([r.ci_high for r in rs]) * 100
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0, label="95% CI (Wilson)")
            label = "Success rate" if g == 0 else label
        ax.plot(xs, rate, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=label, zorder=3)
        # Direct label at the line end (only when there are few lines)
        if len(groups) <= 4 and len(xs):
            ax.annotate(f"{rate[-1]:.0f}%", (xs[-1], rate[-1]), textcoords="offset points",
                        xytext=(8, 0), va="center", fontsize=9, color=_TEXT_1)

    n_trials = sorted({r.num_trials for r in results})
    n_str = f"n = {n_trials[0]} trials per point" if len(n_trials) == 1 else "n varies per point"

    ax.set_title(title, loc="left", fontsize=13, color=_TEXT_1, fontweight="bold", pad=22)
    ax.text(0, 1.015, n_str, transform=ax.transAxes, fontsize=9, color=_TEXT_2, va="bottom")
    ax.set_xlabel(x_label, color=_TEXT_2)
    ax.set_ylabel("Success rate (%)", color=_TEXT_2)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    if all_x:
        ticks = sorted(all_x)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{s:g}" for s in ticks])
        span = (ticks[-1] - ticks[0]) or 1.0
        ax.set_xlim(ticks[0] - 0.04 * span, ticks[-1] + 0.12 * span)  # room for end labels
    ax.grid(axis="y", color=_GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=_TEXT_2)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=_TEXT_1)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        fig.savefig(os.path.splitext(save_path)[0] + ".svg")
    if show:
        plt.show()
    return fig


def default_config() -> MBDConfig:
    """Same planner settings as stat_mbd.main()."""
    return MBDConfig(
        env_name="tt2d",
        case="parking",
        motion_preference=0,
        enable_demo=False,
        Nsample=5000,
        Hsample=30,
        Ndiffuse=100,
        render=False,
        save_animation=False,
        show_animation=False,
        save_denoising_animation=False,
        verbose=False,
        enable_shielded_rollout_collision=True,
        enable_shielded_rollout_hitch=True,
        enable_projection=False,
        enable_guidance=False,
        terminal_reward_weight=5.0,
        terminal_reward_threshold=20.0,
        temp_sample=0.00001,
        steering_weight=0.01,
        reward_threshold=50.0,
        k_switch=3.0,
        hitch_angle_weight=0.01,
        d_thr_factor=1.0,
        num_trailers=1,
    )


def main():
    parser = argparse.ArgumentParser(description="Success rate of the MBD planner vs control and state noise")
    parser.add_argument("--control-range", type=float, nargs=3, metavar=("START", "STOP", "NUM"),
                        help="Control-noise levels as np.linspace(START, STOP, NUM) "
                             "(default: CONTROL_SIGMAS at the top of this file)")
    parser.add_argument("--state-range", type=float, nargs=3, metavar=("START", "STOP", "NUM"),
                        help="State-noise levels as np.linspace(START, STOP, NUM) "
                             "(default: STATE_SIGMAS at the top of this file)")
    parser.add_argument("--control-sigmas", type=float, nargs="+",
                        help="Explicit control-noise levels (overrides --control-range)")
    parser.add_argument("--state-sigmas", type=float, nargs="+",
                        help="Explicit state-noise levels (overrides --state-range)")
    parser.add_argument("--trials", type=int, default=20, help="Trials per (control, state) point")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--goal-threshold", type=float, default=4.0,
                        help="Final position error [m] counted as success")
    parser.add_argument("--out-dir", type=str, default="noise_results")
    parser.add_argument("--plot-only", type=str, default=None,
                        help="Path to an existing noise_sweep.json: only re-plot it")
    parser.add_argument("--show", action="store_true", help="Show the plot windows")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger('jax').setLevel(logging.WARNING)

    if args.plot_only:
        results = load_results(args.plot_only)
        out_dir = os.path.dirname(os.path.abspath(args.plot_only))
    else:
        control_sigmas = (args.control_sigmas if args.control_sigmas is not None
                          else make_sigmas(*args.control_range) if args.control_range
                          else [round(float(v), 6) for v in CONTROL_SIGMAS])
        state_sigmas = (args.state_sigmas if args.state_sigmas is not None
                        else make_sigmas(*args.state_range) if args.state_range
                        else [round(float(v), 6) for v in STATE_SIGMAS])
        print(f"Control σ levels: {control_sigmas}")
        print(f"State σ levels:   {state_sigmas}")
        print(f"Grid: {len(control_sigmas)} x {len(state_sigmas)} = "
              f"{len(control_sigmas) * len(state_sigmas)} points x {args.trials} trials")

        config = default_config()
        results = run_noise_sweep(config, control_sigmas, state_sigmas,
                                  args.trials, args.seed, args.goal_threshold,
                                  verbose=not args.quiet)
        json_path = save_results(results, args.out_dir, config)
        out_dir = args.out_dir
        print(f"\nSaved results to {json_path}")

    # One plot per swept axis (skip an axis that has a single level)
    for axis, key in (("control", "control_sigma"), ("state", "state_sigma")):
        if len({getattr(r, key) for r in results}) > 1:
            plot_path = os.path.join(out_dir, f"success_vs_{axis}_sigma.png")
            plot_success_vs_sigma(results, x=axis, save_path=plot_path, show=args.show)
            print(f"Saved plot to {plot_path}")

    print("\n  control σ | state σ | success | 95% CI        | collision | jackknife")
    for r in sorted(results, key=lambda r: (r.state_sigma, r.control_sigma)):
        print(f"  {r.control_sigma:9.3f} | {r.state_sigma:7.3f} | {r.success_rate:6.1%} | "
              f"{r.ci_low:5.1%}-{r.ci_high:5.1%} | {r.collision_rate:8.1%}  | {r.jackknife_rate:8.1%}")


if __name__ == "__main__":
    main()
