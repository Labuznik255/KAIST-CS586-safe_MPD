"""
Visualize shielding on noisy copies of one candidate
====================================================

Draws ONE candidate action sequence and noisy copies of it,

    copy = clip(Y0 + noise_std * N(0, I), -1, 1)

each rolled out with the model and the chosen shield (mbd.utils.shielded_step):

    --shield none       plain dynamics; red = the copy hits an obstacle
    --shield classical  backup policy when collision is detected on the proposed step
    --shield robust     backup policy when n_detected / robust_num_noise > robust_collision_threshold
                        (detection on noisy copies of each step's action, as in diffusion)

With a shield, a copy is red if the backup policy fired at least once, and an 'x' marks
the first step where it fired (the copy then brakes, so it may stop short of the obstacle).
The candidate is the planner's final plan (default) or a random sample around it.

Usage:
    python tests/visualize_robust_shielding.py
    python tests/visualize_robust_shielding.py --num-noise 100 --noise-std 0.3 --shield robust
    python tests/visualize_robust_shielding.py --candidate random --shield none
"""

import argparse
import os

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import mbd
from mbd.envs.env import Env
from mbd.planners.mbd_planner import MBDConfig, run_diffusion
from mbd.utils import shielded_step


def make_rollout(env, shield, config):
    """Batched model rollout returning states (initial state + warm-up step prepended) and per-step flags.

    flags = state.collision for shield='none', state.shield_active otherwise.
    """
    robust = (config.robust_num_noise, config.robust_noise_std, config.robust_collision_threshold)
    if shield == "none":
        step_fn = lambda s, u, k: env._step_internal(s, u, env.visualization_mode)
    elif shield == "classical":
        step_fn = lambda s, u, k: shielded_step(env, s, u)
    else:
        step_fn = lambda s, u, k: shielded_step(env, s, u, k, robust=robust)

    def rollout(state, us, key):
        keys = jax.random.split(key, us.shape[0] + 1)
        state0 = step_fn(state, jnp.zeros_like(us[0]), keys[0])

        def body(s, uk):
            s = step_fn(s, *uk)
            flag = s.collision if shield == "none" else s.shield_active
            return s, (s.pipeline_state, flag)

        _, (qs, flags) = jax.lax.scan(body, state0, (us, keys[1:]))
        qs = jnp.concatenate([state.pipeline_state[None], state0.pipeline_state[None], qs])
        return qs, flags

    return jax.jit(jax.vmap(rollout, in_axes=(None, 0, 0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", choices=["plan", "random"], default="plan",
                   help="plan: the planner's final Y0; random: Y0 + N(0, candidate_std)")
    p.add_argument("--candidate-std", type=float, default=0.3)
    p.add_argument("--num-noise", type=int, default=None, help="default: config.robust_num_noise")
    p.add_argument("--noise-std", type=float, default=None, help="default: config.robust_noise_std")
    p.add_argument("--shield", choices=["none", "classical", "robust"], default="classical")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output image (default: results/<env>/robust_shielding.png)")
    a = p.parse_args()

    config = MBDConfig(render=False, save_animation=False, show_animation=False,
                       save_denoising_animation=False, closed_loop=False)
    num_noise = a.num_noise or config.robust_num_noise
    noise_std = a.noise_std if a.noise_std is not None else config.robust_noise_std
    
    # Create environment
    env = mbd.envs.get_env(
        config.env_name, 
        case=config.case, 
        dt=config.dt, 
        H=config.Hsample,
        motion_preference=config.motion_preference,
        collision_penalty=config.collision_penalty,
        enable_shielded_rollout_collision=config.enable_shielded_rollout_collision,
        hitch_penalty=config.hitch_penalty,
        enable_shielded_rollout_hitch=config.enable_shielded_rollout_hitch,
        enable_projection=config.enable_projection,
        enable_guidance=config.enable_guidance,
        reward_threshold=config.reward_threshold,
        ref_reward_threshold=config.ref_reward_threshold,
        max_w_theta=config.max_w_theta,
        hitch_angle_weight=config.hitch_angle_weight,
        # physical parameters
        l1=config.l1,
        l2=config.l2,
        lh=config.lh,
        lf1=config.lf1,
        lr=config.lr,
        lf2=config.lf2,
        lr2=config.lr2,
        tractor_width=config.tractor_width,
        trailer_width=config.trailer_width,
        # input constraints
        v_max=config.v_max,
        delta_max_deg=config.delta_max_deg,
        # acceleration control constraints
        a_max=config.a_max,
        omega_max=config.omega_max,
        # reward shaping parameters
        d_thr_factor=config.d_thr_factor,
        k_switch=config.k_switch,
        steering_weight=config.steering_weight,
        preference_penalty_weight=config.preference_penalty_weight,
        heading_reward_weight=config.heading_reward_weight,
        terminal_reward_threshold=config.terminal_reward_threshold,
        terminal_reward_weight=config.terminal_reward_weight,
        ref_pos_weight=config.ref_pos_weight,
        ref_theta1_weight=config.ref_theta1_weight,
        ref_theta2_weight=config.ref_theta2_weight,
        num_trailers=config.num_trailers,
        state_noise_std=config.state_noise_std,
        control_noise_std=config.control_noise_std,
    )

    print("Planning the candidate...")
    _, Y0, _, _ = run_diffusion(args=config, env=env)
    rng = jax.random.PRNGKey(a.seed)
    rng, rng_c, rng_n = jax.random.split(rng, 3)
    if a.candidate == "random":
        Y0 = jnp.clip(Y0 + a.candidate_std * jax.random.normal(rng_c, Y0.shape), -1.0, 1.0)

    # Noisy copies, exactly as in robust shielding
    eps = jax.random.normal(rng_n, (num_noise,) + Y0.shape)
    Y_noised = jnp.clip(Y0[None] + noise_std * eps, -1.0, 1.0)

    rollout = make_rollout(env, a.shield, config)
    state_init = env.reset(jax.random.PRNGKey(0))
    rng, rng_r = jax.random.split(rng)
    qs_cand, cols_cand = rollout(state_init, Y0[None], rng_r[None])
    qs, cols = rollout(state_init, Y_noised, jax.random.split(rng, num_noise))
    collided = cols.any(axis=1)
    ratio = float(collided.mean())

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    env.render(ax, jnp.zeros((0, state_init.pipeline_state.shape[0])))  # obstacles + limits only
    for k in range(num_noise):
        color = "tab:red" if collided[k] else "tab:blue"
        ax.plot(qs[k, :, 0], qs[k, :, 1], color=color, alpha=0.35, linewidth=1)
        if collided[k]:
            t = int(jnp.argmax(cols[k])) + 2  # +2: initial state and warm-up step are prepended
            ax.plot(qs[k, t, 0], qs[k, t, 1], "x", color="tab:red", markersize=7)
    cand_color = "darkred" if bool(cols_cand.any()) else "black"
    ax.plot(qs_cand[0, :, 0], qs_cand[0, :, 1], color=cand_color, linewidth=2.5)
    ax.plot(*env.x0[:2], "go", markersize=8)
    ax.plot(*env.xg[:2], "g*", markersize=14)

    ax.legend(handles=[
        Line2D([], [], color=cand_color, lw=2.5, label="candidate"),
        Line2D([], [], color="tab:blue", label=f"noisy copy, no event ({int((~collided).sum())})"),
        Line2D([], [], color="tab:red",
               label=f"noisy copy, {'collided' if a.shield == 'none' else 'backup fired'} ({int(collided.sum())})"),
        Line2D([], [], color="tab:red", marker="x", ls="",
               label="first collision" if a.shield == "none" else "first backup step"),
    ], loc="upper right")
    ax.set_title(f"Shield: {a.shield} — copies σ={noise_std}, {num_noise} copies, "
                 f"{'collided' if a.shield == 'none' else 'backup fired'} in {ratio:.0%}")

    out = a.out or os.path.join(mbd.__path__[0], "..", "results", config.env_name, "robust_shielding.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[{a.shield}] {'collided' if a.shield == 'none' else 'backup fired'}: "
          f"{int(collided.sum())}/{num_noise} copies")
    print(f"Saved {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
