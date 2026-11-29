"""
Closed-Loop (Receding-Horizon) Evaluation for MBD Planner
=========================================================

Sweeps the chunk size n_exec of ``run_closed_loop`` and measures the success rate:
plan Hsample steps, execute the first n_exec on the real (noisy) system, replan, ...
for the same total number of steps as open loop (Hsample). n_exec = Hsample is a single
plan, i.e. open loop, so it is the baseline at the right end of the plot.

Optionally repeats the sweep at several noise levels (control sigma x state sigma, see
``noise_mbd.py``), drawn as one line per noise level.

Every (n_exec, noise) point uses the SAME initial conditions and per-trial seeds.
Trial setup and success evaluation are reused from ``stat_mbd.py``.

Usage:
    python tests/closed_loop_mbd.py                                    # N_EXECS x CONTROL_SIGMAS x STATE_SIGMAS
    python tests/closed_loop_mbd.py --n-execs 1 5 10 50 --trials 30
    python tests/closed_loop_mbd.py --control-sigmas 0 0.1 0.3 --state-sigmas 0
    python tests/closed_loop_mbd.py --plot-only closed_loop_results/closed_loop_sweep.json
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

# Make both the repo root (for `mbd`) and this tests/ folder importable
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_TESTS_DIR, '..'))
sys.path.insert(0, _TESTS_DIR)

from mbd.planners.mbd_planner import MBDConfig, run_closed_loop, clear_jit_cache
from stat_mbd import (
    sample_initial_conditions,
    create_trial_environment,
    evaluate_trial_result,
)
from noise_mbd import wilson_interval, _SERIES, _TEXT_1, _TEXT_2, _GRID


# ---- Sweep values (edit here) -----------------------------------------------------
# Chunk sizes: actions executed per plan. Values above Hsample are dropped and Hsample
# (open loop) is always added.
N_EXECS = [1, 2, 5, 10, 25, 50]
# Noise levels; every (control, state) pair becomes one line in the plots
CONTROL_SIGMAS = [0.0, 0.2]
STATE_SIGMAS = [0.0]


@dataclass
class ClosedLoopResult:
    """Aggregate results for one (n_exec, control sigma, state sigma) point."""
    n_exec: int
    num_plans: int
    control_sigma: float
    state_sigma: float
    num_trials: int
    successful_trials: int
    success_rate: float
    ci_low: float           # Wilson 95% interval on success rate
    ci_high: float
    collision_rate: float
    jackknife_rate: float
    avg_position_error: float      # over all trials (successful or not)
    avg_pure_diffusion_time: float  # summed over the plans of one trial, averaged over trials


def evaluate_point(config: MBDConfig,
                   n_exec: int,
                   control_sigma: float,
                   state_sigma: float,
                   trial_configs,
                   seed: int = 42,
                   goal_position_threshold: float = 4.0,
                   verbose: bool = True) -> ClosedLoopResult:
    """Run every trial in closed loop at one (n_exec, noise) point and aggregate."""
    n = len(trial_configs)
    successes, collisions, jackknifes = 0, 0, 0
    pos_errors, diff_times = [], []
    num_plans = -(-config.Hsample // n_exec)
    tag = f"n_exec={n_exec:3d} σu={control_sigma:.3f} σx={state_sigma:.3f}"

    for i, tc in enumerate(trial_configs):
        env = create_trial_environment(config, tc)
        # Set before env.step is compiled for this env object (self is static in jit)
        env.control_noise_std = float(control_sigma)
        env.state_noise_std = float(state_sigma)

        # Same seed per trial at every point (common random numbers)
        trial_cfg = replace(config, seed=seed + i)
        _, _, trajectory_states, timing_info = run_closed_loop(args=trial_cfg, env=env, n_exec=n_exec)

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
                  f"collision {res['collision']!s:5} | jackknife {res['jackknife']!s:5} | "
                  f"diffusion {timing_info['pure_diffusion_time']:.2f}s")

    lo, hi = wilson_interval(successes, n)
    return ClosedLoopResult(
        n_exec=int(n_exec),
        num_plans=int(num_plans),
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


def run_closed_loop_sweep(config: MBDConfig,
                          n_execs: Sequence[int],
                          control_sigmas: Sequence[float] = (0.0,),
                          state_sigmas: Sequence[float] = (0.0,),
                          num_trials: int = 20,
                          seed: int = 42,
                          goal_position_threshold: float = 4.0,
                          verbose: bool = True) -> List[ClosedLoopResult]:
    """Evaluate every n_exec at every noise level, on the same trials."""
    n_execs = sorted({int(k) for k in n_execs if 1 <= int(k) <= config.Hsample} | {config.Hsample})
    trial_configs = sample_initial_conditions(num_trials, seed)
    noise_points = [(cs, ss) for ss in state_sigmas for cs in control_sigmas]
    total = len(noise_points) * len(n_execs)
    results, k = [], 0
    for cs, ss in noise_points:
        # The compiled env.step reads the noise stds as constants: recompile per noise level
        clear_jit_cache()
        for n_exec in n_execs:
            k += 1
            if verbose:
                print(f"\n=== [{k}/{total}] n_exec = {n_exec} ({-(-config.Hsample // n_exec)} plans), "
                      f"control σ = {cs:.3f}, state σ = {ss:.3f} ({len(trial_configs)} trials) ===")
            t0 = time.time()
            r = evaluate_point(config, n_exec, cs, ss, trial_configs, seed,
                               goal_position_threshold, verbose)
            results.append(r)
            if verbose:
                print(f"  -> success {r.success_rate:.1%} [95% CI {r.ci_low:.1%}-{r.ci_high:.1%}] | "
                      f"collision {r.collision_rate:.1%} | jackknife {r.jackknife_rate:.1%} | "
                      f"diffusion/trial {r.avg_pure_diffusion_time:.2f}s | {time.time() - t0:.1f}s")
    return results


def save_results(results: List[ClosedLoopResult], out_dir: str, config: Optional[MBDConfig] = None) -> str:
    """Save sweep results as JSON (for --plot-only) and CSV. Returns the JSON path."""
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "closed_loop_sweep.json")
    payload = {"results": [asdict(r) for r in results]}
    if config is not None:
        payload["config"] = {k: v for k, v in asdict(config).items()
                             if isinstance(v, (int, float, str, bool, type(None)))}
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    csv_path = os.path.join(out_dir, "closed_loop_sweep.csv")
    fields = list(asdict(results[0]).keys()) if results else []
    with open(csv_path, "w") as f:
        f.write(",".join(fields) + "\n")
        for r in results:
            d = asdict(r)
            f.write(",".join(str(d[k]) for k in fields) + "\n")
    return json_path


def load_results(json_path: str) -> List[ClosedLoopResult]:
    with open(json_path) as f:
        payload = json.load(f)
    return [ClosedLoopResult(**d) for d in payload["results"]]


def plot_vs_n_exec(results: List[ClosedLoopResult],
                   metric: str = "success_rate",
                   save_path: Optional[str] = "closed_loop_success.png",
                   show: bool = False,
                   title: Optional[str] = None):
    """
    Plot a metric against n_exec (log x-axis), one line per noise level.

    Args:
        metric: "success_rate" (%, with a Wilson 95% band when there is a single line)
                or "avg_pure_diffusion_time" (seconds of diffusion per trial).

    The largest n_exec is a single plan (open loop) and is labelled as such.
    Returns the matplotlib Figure. Saves a .png, plus an .svg next to it, if save_path is given.
    """
    assert metric in ("success_rate", "avg_pure_diffusion_time")
    is_rate = metric == "success_rate"
    title = title or ("Success rate vs closed-loop chunk size" if is_rate
                      else "Diffusion time vs closed-loop chunk size")

    groups = sorted({(r.control_sigma, r.state_sigma) for r in results})
    if len(groups) > len(_SERIES):
        print(f"Warning: {len(groups)} noise levels but only {len(_SERIES)} colors; "
              f"plotting the first {len(_SERIES)}")
        groups = groups[:len(_SERIES)]
    vary_c = len({g[0] for g in groups}) > 1
    vary_s = len({g[1] for g in groups}) > 1

    def group_label(cs, ss):
        parts = []
        if vary_c or not vary_s:
            parts.append(f"control σ = {cs:g}")
        if vary_s or ss != 0:
            parts.append(f"state σ = {ss:g}")
        return ", ".join(parts)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    all_x = set()
    for color, (cs, ss) in zip(_SERIES, groups):
        rs = sorted([r for r in results if (r.control_sigma, r.state_sigma) == (cs, ss)],
                    key=lambda r: r.n_exec)
        xs = np.array([r.n_exec for r in rs])
        ys = np.array([getattr(r, metric) for r in rs]) * (100 if is_rate else 1)
        all_x.update(xs.tolist())
        if is_rate and len(groups) == 1:
            lo = np.array([r.ci_low for r in rs]) * 100
            hi = np.array([r.ci_high for r in rs]) * 100
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0, label="95% CI (Wilson)")
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=group_label(cs, ss), zorder=3)
        # Direct label at the closed-loop end (n_exec = 1 side) when there are few lines
        if len(groups) <= 4 and len(xs):
            txt = f"{ys[0]:.0f}%" if is_rate else f"{ys[0]:.1f}s"
            ax.annotate(txt, (xs[0], ys[0]), textcoords="offset points", xytext=(-8, 0),
                        ha="right", va="center", fontsize=9, color=_TEXT_1)

    n_trials = sorted({r.num_trials for r in results})
    n_str = f"n = {n_trials[0]} trials per point" if len(n_trials) == 1 else "n varies per point"
    horizon = max(all_x) if all_x else 0
    ax.set_title(title, loc="left", fontsize=13, color=_TEXT_1, fontweight="bold", pad=22)
    ax.text(0, 1.015, f"{n_str} · same {horizon} executed steps for every chunk size",
            transform=ax.transAxes, fontsize=9, color=_TEXT_2, va="bottom")
    ax.set_xlabel("Actions executed per plan, n_exec (log scale)", color=_TEXT_2)
    ax.set_ylabel("Success rate (%)" if is_rate else "Diffusion time per trial (s)", color=_TEXT_2)

    ax.set_xscale("log")
    if all_x:
        ticks = sorted(all_x)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}\n(open loop)" if t == horizon else f"{t}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(ticks[0] / 1.6, ticks[-1] * 1.3)  # room for the direct labels on the left
    if is_rate:
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 20))
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=_GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=_TEXT_2)
    ax.legend(frameon=False, fontsize=9, loc="best", labelcolor=_TEXT_1)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        fig.savefig(os.path.splitext(save_path)[0] + ".svg")
    if show:
        plt.show()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Success rate of closed-loop MBD vs chunk size n_exec")
    parser.add_argument("--n-execs", type=int, nargs="+", default=None,
                        help="Chunk sizes to test (default: N_EXECS at the top of this file; "
                             "Hsample = open loop is always added)")
    parser.add_argument("--control-sigmas", type=float, nargs="+", default=None,
                        help="Control-noise levels (default: CONTROL_SIGMAS)")
    parser.add_argument("--state-sigmas", type=float, nargs="+", default=None,
                        help="State-noise levels (default: STATE_SIGMAS)")
    parser.add_argument("--trials", type=int, default=20, help="Trials per point")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--goal-threshold", type=float, default=4.0,
                        help="Final position error [m] counted as success")
    parser.add_argument("--out-dir", type=str, default="closed_loop_results")
    parser.add_argument("--plot-only", type=str, default=None,
                        help="Path to an existing closed_loop_sweep.json: only re-plot it")
    parser.add_argument("--show", action="store_true", help="Show the plot windows")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger('jax').setLevel(logging.WARNING)

    if args.plot_only:
        results = load_results(args.plot_only)
        out_dir = os.path.dirname(os.path.abspath(args.plot_only))
    else:
        config = MBDConfig()
        n_execs = args.n_execs if args.n_execs is not None else N_EXECS
        control_sigmas = args.control_sigmas if args.control_sigmas is not None else CONTROL_SIGMAS
        state_sigmas = args.state_sigmas if args.state_sigmas is not None else STATE_SIGMAS
        n_execs_used = sorted({k for k in n_execs if 1 <= k <= config.Hsample} | {config.Hsample})
        print(f"Planner: {config.env_name}, Nsample={config.Nsample}, Hsample={config.Hsample}, "
              f"Ndiffuse={config.Ndiffuse}")
        print(f"n_exec values: {n_execs_used} (plans per trial: "
              f"{[-(-config.Hsample // k) for k in n_execs_used]})")
        print(f"Noise levels: control σ {list(control_sigmas)} x state σ {list(state_sigmas)}")

        results = run_closed_loop_sweep(config, n_execs, control_sigmas, state_sigmas,
                                        args.trials, args.seed, args.goal_threshold,
                                        verbose=not args.quiet)
        json_path = save_results(results, args.out_dir, config)
        out_dir = args.out_dir
        print(f"\nSaved results to {json_path}")

    for metric, name in (("success_rate", "success_vs_n_exec"),
                         ("avg_pure_diffusion_time", "diffusion_time_vs_n_exec")):
        plot_path = os.path.join(out_dir, f"{name}.png")
        plot_vs_n_exec(results, metric=metric, save_path=plot_path, show=args.show)
        print(f"Saved plot to {plot_path}")

    print("\n  n_exec | plans | control σ | state σ | success | 95% CI        | collision | jackknife | diffusion/trial")
    for r in sorted(results, key=lambda r: (r.state_sigma, r.control_sigma, r.n_exec)):
        print(f"  {r.n_exec:6d} | {r.num_plans:5d} | {r.control_sigma:9.3f} | {r.state_sigma:7.3f} | "
              f"{r.success_rate:6.1%} | {r.ci_low:5.1%}-{r.ci_high:5.1%} | {r.collision_rate:8.1%}  | "
              f"{r.jackknife_rate:8.1%}  | {r.avg_pure_diffusion_time:8.2f}s")


if __name__ == "__main__":
    main()
