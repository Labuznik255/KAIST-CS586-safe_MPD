import jax
from jax import numpy as jnp
from flax import struct
from functools import partial
import numpy as np

from .tt2d import TractorTrailer2d, State, euler
from ..robust.ilqr_backup import ILQRBackupParams, solve_ilqr_backup

"""
Created on July 21st, 2025
@author: Taekyung Kim

@description: 
Implement acceleration-controlled tractor-trailer dynamics.
State: [px, py, theta1, theta2, v, delta] (6D)
Control: [a, omega] where a = v_dot, omega = delta_dot
"""

class AccTractorTrailer2d(TractorTrailer2d):
    """
    Acceleration-controlled Tractor-Trailer 2D
    State: [px, py, theta1, theta2, v, delta]
    Action: [a, omega] - acceleration and steering rate
    """
    
    def __init__(self, **kwargs):
        # Add acceleration-specific parameters with reasonable defaults
        self.a_max = kwargs.pop('a_max', 2.0)  # maximum acceleration [m/s²]
        self.omega_max = kwargs.pop('omega_max', 1.0)  # maximum steering rate [rad/s]
        self.terminal_velocity_weight = max(0.0, float(kwargs.pop('terminal_velocity_weight', 0.0)))
        
        # Initialize parent class
        super().__init__(**kwargs)
        
        # Pre-compute constants for JIT optimization
        # Use larger time step for predictive rollout to reduce computation
        self._rollout_dt = 1.0  # seconds - larger dt for rollout; it is for prediction only
        self._v_threshold = 0.01  # velocity threshold for rollout decision
        self._max_rollout_steps = int(2.0 * (self.v_max-0.0) / (self.a_max * self._rollout_dt))
        # Accurate braking rollout settings when robust tube tightening is enabled
        # (avoids coarse dt=1.0s Euler hitch-angle overshoot & velocity reversal past zero)
        self._robust_rollout_dt = float(self.dt)
        self._robust_max_rollout_steps = max(
            4, int(np.ceil(float(self.v_max) / max(float(self.a_max) * self._robust_rollout_dt, 1e-4))) + 1
        )
        self._ilqr_horizon = 10
        self._ilqr_dt = 0.25
        self._ilqr_v_stop_tol = 0.10
        self._rebuild_acc_robust_schedules()
        
        # Override initial state to include v and delta (initialized to zero)
        if hasattr(self, 'x0'):
            # Extend existing x0 with v=0, delta=0
            self.x0 = jnp.concatenate([self.x0, jnp.array([0.0, 0.0])])
        else:
            # Default 6D initial state
            self.x0 = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            
        if hasattr(self, 'xg'):
            # Extend existing xg with v=0, delta=0 (goal velocities)
            self.xg = jnp.concatenate([self.xg, jnp.array([0.0, 0.0])])
        else:
            # Default 6D goal state
            self.xg = jnp.array([3.0, 0.0, np.pi, np.pi, 0.0, 0.0])

    def set_init_pos(self, x=None, y=None, dx=None, dy=None, theta1=0.0, theta2=0.0, v=0.0, delta=0.0):
        """
        Set initial position for acceleration-controlled tractor-trailer.
        Extended to include initial velocity and steering angle.
        """
        # Call parent method to set position and angles
        super().set_init_pos(x, y, dx, dy, theta1, theta2)
        
        # Extend to 6D state with initial v and delta
        self.x0 = jnp.concatenate([self.x0, jnp.array([v, delta])])

    def set_goal_pos(self, x=None, y=None, theta1=None, theta2=None, v=0.0, delta=0.0):
        """
        Set goal position for acceleration-controlled tractor-trailer.
        Extended to include goal velocity and steering angle.
        """
        # Call parent method to set position and angles
        super().set_goal_pos(x, y, theta1, theta2)
        
        # Extend to 6D state with goal v and delta
        self.xg = jnp.concatenate([self.xg, jnp.array([v, delta])])

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: jax.Array):
        """Resets the environment to an initial state."""
        return State(
            self.x0,
            self.x0,
            jnp.array(0.0, dtype=self.x0.dtype),
            jnp.array(0.0, dtype=self.x0.dtype),
            jnp.zeros(2, dtype=self.x0.dtype),
            jnp.array(False),
            rng,
            jnp.array(0, dtype=jnp.int32),
        )

    @partial(jax.jit, static_argnums=(0,))
    def input_scaler(self, u_normalized):
        """Scale normalized inputs [-1, 1] to actual input ranges for acceleration control"""
        a = u_normalized[0] * self.a_max  # acceleration
        omega = u_normalized[1] * self.omega_max  # steering rate
        return jnp.array([a, omega])

    @partial(jax.jit, static_argnums=(0,))
    def tractor_trailer_dynamics(self, x, u):
        """
        Acceleration-controlled tractor-trailer dynamics
        State: [px, py, theta1, theta2, v, delta]
        Input: [a, omega] (already scaled)
        """
        px, py, theta1, theta2, v, delta = x
        a, omega = u
        
        # Clip velocity and steering to physical limits
        v = jnp.clip(v, -self.v_max, self.v_max)
        delta = jnp.clip(delta, -self.delta_max, self.delta_max)
        
        # Position dynamics (same as kinematic model)
        px_dot = v * jnp.cos(theta1)
        py_dot = v * jnp.sin(theta1)
        theta1_dot = (v / self.l1) * jnp.tan(delta)
        theta2_dot = (v / self.l2) * (
            jnp.sin(theta1 - theta2) - 
            (self.lh / self.l1) * jnp.cos(theta1 - theta2) * jnp.tan(delta)
        )
        
        # Velocity dynamics
        v_dot = a
        delta_dot = omega
        
        return jnp.array([px_dot, py_dot, theta1_dot, theta2_dot, v_dot, delta_dot])

    @partial(jax.jit, static_argnums=(0,))
    def tractor_trailer_dynamics_perturbed(self, x, u):
        """
        Acceleration-controlled tractor-trailer dynamics using time-invariant perturbed model parameters.
        """
        px, py, theta1, theta2, v, delta = x
        a, omega = u

        v = jnp.clip(v, -self.v_max, self.v_max)
        delta = jnp.clip(delta, -self.delta_max, self.delta_max)

        px_dot = v * jnp.cos(theta1)
        py_dot = v * jnp.sin(theta1)
        theta1_dot = (v / self.l1_perturbed) * jnp.tan(delta)
        theta2_dot = (v / self.l2_perturbed) * (
            jnp.sin(theta1 - theta2) -
            (self.lh_perturbed / self.l1_perturbed) * jnp.cos(theta1 - theta2) * jnp.tan(delta)
        )

        v_dot = a
        delta_dot = omega

        return jnp.array([px_dot, py_dot, theta1_dot, theta2_dot, v_dot, delta_dot])

    @partial(jax.jit, static_argnums=(0,))
    def step_perturbed(self, state: State, action: jax.Array) -> State:
        """
        Execute one timestep in the perturbed simulation environment (Levels 0, 1, 2, 3) for 6D acceleration dynamics.
        """
        rng, rng_ctrl, rng_state = jax.random.split(state.rng, 3)
        action_clipped = jnp.clip(action, -1.0, 1.0)
        u_noisy_norm = self.perturb_control(action_clipped, rng_ctrl)
        u_scaled = self.input_scaler(u_noisy_norm)

        q = state.pipeline_state
        x_dot = self.tractor_trailer_dynamics_perturbed(q, u_scaled)
        x_dot_pert = self.perturb_state_dot(x_dot, rng_state)
        q_final = q + self.dt * x_dot_pert

        use_pert_geom = self.perturbation_level == 2
        obstacle_collision = self.check_obstacle_collision(
            q_final[:4], self.obs_circles, self.obs_rectangles, use_perturbed=use_pert_geom
        )
        hitch_violation = self.check_hitch_violation(q_final[:4])

        reward = self.get_reward(q_final[:4])
        reward = jnp.where(obstacle_collision, reward - self.collision_penalty, reward)
        reward = jnp.where(hitch_violation, reward - self.hitch_penalty, reward)
        preference_penalty = self.get_preference_penalty(q_final, u_scaled)
        has_preference = self.motion_preference != 0
        reward = jnp.where(has_preference, reward - preference_penalty, reward)

        return state.replace(
            pipeline_state=q_final,
            obs=q_final,
            reward=jnp.asarray(reward, dtype=q_final.dtype),
            done=jnp.array(0.0, dtype=q_final.dtype),
            applied_action=u_noisy_norm,
            in_backup_mode=state.in_backup_mode,
            rng=rng,
        )

    @partial(jax.jit, static_argnums=(0,))
    def step(self, state: State, action: jax.Array) -> State:
        """Run one timestep of the environment's dynamics."""
        return self._step_internal(state, action, self.visualization_mode)
    
    @partial(jax.jit, static_argnums=(0, 3))  # visualization_mode is static argument 3
    def _step_internal(self, state: State, action: jax.Array, visualization_mode: bool) -> State:
        """Internal step function with explicit visualization_mode parameter."""
        action = jnp.clip(action, -1.0, 1.0)
        # Persist backup mode across steps; once entered, remain in backup
        backup_active_prev = state.in_backup_mode
        # Backup (full braking, zero steering rate). Use sign to decelerate towards zero velocity
        v_curr = state.pipeline_state[4]
        decel_sign_now = jnp.where(v_curr > self._v_threshold, -1.0, jnp.where(v_curr < -self._v_threshold, 1.0, 0.0))
        a_backup = jnp.clip(jnp.abs(v_curr/self.dt), 0, self.a_max)
        u_backup_norm = jnp.array([decel_sign_now * a_backup / self.a_max, 0.0])  # normalized: [-1, 0] or [1,0] depending on sign
        action_eff_norm = jnp.where(backup_active_prev, u_backup_norm, action)
        
        # Scale inputs from normalized [-1, 1] to actual ranges
        u_scaled = self.input_scaler(action_eff_norm)
        
        q = state.pipeline_state
        
        # Handle projection case separately to avoid vmap-of-cond + io_callback issue
        if self.enable_projection:
            # Use control-based projection: optimize control input, then compute resulting state
            u_safe_normalized = self.project_control_to_safe_set(q, action)  # action is normalized
            u_safe_scaled = self.input_scaler(u_safe_normalized)  # Scale to actual ranges
            q_final = euler(self.tractor_trailer_dynamics, q, u_safe_scaled, self.dt)
            q_reward = q_final  # For projection, q_reward = q_final
            obstacle_collision = False  # Guaranteed safe by projection
            hitch_violation = False     # Guaranteed safe by projection
            applied_action = u_safe_normalized
            backup_active_next = backup_active_prev
        elif self.enable_guidance:
            # Use guidance: compute proposed state, apply guidance for reward computation
            q_proposed = euler(self.tractor_trailer_dynamics, q, u_scaled, self.dt)
            q_reward = self.apply_guidance(q_proposed)  # Guided state for reward computation
            
            # During denoising: use q_proposed for kinematic consistency
            # During visualization: use q_reward to show actual guided trajectory
            q_final = q_reward if visualization_mode else q_proposed
            
            obstacle_collision = self.check_obstacle_collision(q_reward[:4], self.obs_circles, self.obs_rectangles)
            hitch_violation = self.check_hitch_violation(q_reward[:4])
            applied_action = action_eff_norm
            backup_active_next = backup_active_prev
        else:
            # Use original conditional logic for non-projection/non-guidance methods
            q_proposed = euler(self.tractor_trailer_dynamics, q, u_scaled, self.dt)
            cone_discount = self._compute_cone_discount(state.step_idx)
            
            def use_shielded_rollout_fn(args):
                q_prop, disc = args
                return self._step_with_shielded_rollout((q, q_prop, disc))
            
            def use_naive_penalty_fn(args):
                q_prop, disc = args
                return self._step_without_shielded_rollout((q_prop, disc))
            
            # Select method based on shielded rollout flags
            use_shielded_rollout = self.enable_shielded_rollout_collision | self.enable_shielded_rollout_hitch
            
            q_final, obstacle_collision, hitch_violation = jax.lax.cond(
                use_shielded_rollout,
                use_shielded_rollout_fn,
                use_naive_penalty_fn,
                (q_proposed, cone_discount)
            )
            q_reward = q_final  # For other methods, q_reward = q_final

            # Determine if fallback should start at this step
            should_fallback = (self.enable_shielded_rollout_collision & obstacle_collision) | \
                              (self.enable_shielded_rollout_hitch & hitch_violation)
            backup_active_next = backup_active_prev | should_fallback 
            applied_action = jnp.where(backup_active_next, u_backup_norm, action)
        
        # Compute reward on q_reward (the state we want to evaluate)
        reward = self.get_reward(q_reward[:4])  # Use first 4 elements for kinematic reward
        
        # Apply penalties using flags (only if violations were checked)
        reward = jnp.where(obstacle_collision, reward - self.collision_penalty, reward)
        reward = jnp.where(hitch_violation, reward - self.hitch_penalty, reward)
        
        # Add preference penalty based on motion direction (use final state and actually applied control)
        u_applied_scaled = self.input_scaler(applied_action)
        preference_penalty = self.get_preference_penalty(q_final, u_applied_scaled)
        has_preference = self.motion_preference != 0
        reward = jnp.where(has_preference, reward - preference_penalty, reward)
        
        # Return q_final as the next state (ensures kinematic consistency)
        # NOTE: since apply fallback for all time steps drop the sample efficiency too much, we allow shielded 
        rng_next, _ = jax.random.split(state.rng)
        return state.replace(pipeline_state=q_final, obs=q_final, reward=jnp.asarray(reward, dtype=q_final.dtype), done=jnp.array(0.0, dtype=q_final.dtype),
                              applied_action=applied_action, in_backup_mode=backup_active_prev, rng=rng_next,
                              step_idx=state.step_idx + jnp.int32(1))

    def _build_schedule_for_times(self, raw_arr: np.ndarray, step0_val: float, times_sec: np.ndarray) -> jnp.ndarray:
        if not self.enable_robust_shielding or raw_arr.size == 0:
            return jnp.zeros(times_sec.shape[0], dtype=jnp.float32)
        if raw_arr.size == 1:
            return jnp.full(times_sec.shape[0], float(raw_arr[0]), dtype=jnp.float32)
        env_arr = np.maximum.accumulate(raw_arr)
        dt_base = max(float(self.dt), 1e-4)
        idxs = np.clip(np.round(times_sec / dt_base).astype(int), 0, env_arr.size - 1)
        vals = np.maximum(step0_val, env_arr[idxs]).astype(np.float32)
        return jnp.asarray(vals, dtype=jnp.float32)

    def _rebuild_acc_robust_schedules(self):
        if not hasattr(self, "_max_rollout_steps"):
            return
        r_steps = getattr(self, "_robust_max_rollout_steps", self._max_rollout_steps)
        r_dt = getattr(self, "_robust_rollout_dt", self._rollout_dt)
        rollout_times = np.arange(1, r_steps + 1, dtype=np.float32) * float(r_dt)
        ilqr_times = np.arange(0, self._ilqr_horizon + 1, dtype=np.float32) * float(self._ilqr_dt)
        self._r_margin_rollout = self._build_schedule_for_times(
            self.tube_obstacle_margin_raw, self._r_margin_step0, rollout_times
        )
        b_roll = self._build_schedule_for_times(
            self.tube_hitch_margin_raw, self._b_margin_step0, rollout_times
        )
        if self.tube_hitch_margin_raw.size > 1:
            b_roll = jnp.minimum(b_roll, jnp.float32(0.25 * float(self.phi_max)))
        self._b_margin_rollout = b_roll
        self._r_margin_ilqr = self._build_schedule_for_times(
            self.tube_obstacle_margin_raw, self._r_margin_step0, ilqr_times
        )
        b_ilqr = self._build_schedule_for_times(
            self.tube_hitch_margin_raw, self._b_margin_step0, ilqr_times
        )
        if self.tube_hitch_margin_raw.size > 1:
            b_ilqr = jnp.minimum(b_ilqr, jnp.float32(0.25 * float(self.phi_max)))
        self._b_margin_ilqr = b_ilqr
        self._clear_safety_jit_caches()

    def _init_robust_margins(
        self,
        r_tube=0.0,
        b_hitch=0.0,
        enable_robust_shielding: bool = False,
        enable_ilqr_backup: bool = False,
        ilqr_iters: int = 4,
        enable_discounted_cone: bool = False,
        cone_discount_gamma: float = 0.92,
        cone_min_scale: float = 0.0,
    ):
        super()._init_robust_margins(
            r_tube=r_tube,
            b_hitch=b_hitch,
            enable_robust_shielding=enable_robust_shielding,
            enable_ilqr_backup=enable_ilqr_backup,
            ilqr_iters=ilqr_iters,
            enable_discounted_cone=enable_discounted_cone,
            cone_discount_gamma=cone_discount_gamma,
            cone_min_scale=cone_min_scale,
        )
        self._rebuild_acc_robust_schedules()

    @partial(jax.jit, static_argnums=(0,))
    def _step_with_shielded_rollout(self, data):
        """Step function with shielded rollout enabled"""
        if len(data) == 3:
            q, q_proposed, cone_discount = data
        else:
            q, q_proposed = data
            cone_discount = jnp.float32(1.0)
        return self.shielded_rollout(q, q_proposed, cone_discount)
    
    @partial(jax.jit, static_argnums=(0,))
    def _step_without_shielded_rollout(self, data):
        """Step function with simple forward dynamics (no shielded rollout)"""
        if isinstance(data, tuple) and len(data) == 2:
            q_proposed, cone_discount = data
        else:
            q_proposed = data
            cone_discount = jnp.float32(1.0)
        obs_m = (
            jnp.maximum(jnp.float32(self._r_geom_floor), cone_discount * self._r_margin_step0)
            if self.enable_robust_shielding
            else 0.0
        )
        hitch_m = cone_discount * self._b_margin_step0 if self.enable_robust_shielding else 0.0
        # Check collision and hitch violations on q_proposed (for penalty computation)
        obstacle_collision = self.check_obstacle_collision(
            q_proposed[:4], self.obs_circles, self.obs_rectangles, False, obs_m
        )
        hitch_violation = self.check_hitch_violation(q_proposed[:4], hitch_m)
        
        return q_proposed, obstacle_collision, hitch_violation

    @partial(jax.jit, static_argnums=(0,))
    def _verify_ilqr_stage2(self, data):
        """Stage-2 branchless iLQR backup optimization + exact binary tightened verification."""
        if isinstance(data, tuple) and len(data) == 2:
            q_cand, cone_discount = data
        else:
            q_cand = data
            cone_discount = jnp.float32(1.0)
        r_ilqr = jnp.maximum(jnp.float32(self._r_geom_floor), cone_discount * self._r_margin_ilqr)
        b_ilqr = cone_discount * self._b_margin_ilqr
        params = ILQRBackupParams(
            dt=self._ilqr_dt,
            l1=self.l1,
            l2=self.l2,
            lh=self.lh,
            lf1=self.lf1,
            lr=self.lr,
            lf2=self.lf2,
            lr2=self.lr2,
            tractor_width=self.tractor_width,
            trailer_width=self.trailer_width,
            v_max=self.v_max,
            delta_max=self.delta_max,
            a_max=self.a_max,
            omega_max=self.omega_max,
            phi_max=self.phi_max,
        )
        xs_ilqr, _, _ = solve_ilqr_backup(
            q_cand,
            self.obs_circles,
            self.obs_rectangles,
            r_ilqr,
            b_ilqr,
            params,
            n_iters=self.ilqr_iters,
            horizon=self._ilqr_horizon,
        )
        cols = jax.vmap(
            lambda xk, rk: self.check_obstacle_collision(
                xk[:4], self.obs_circles, self.obs_rectangles, False, rk
            )
        )(xs_ilqr, r_ilqr)
        hitches = jax.vmap(lambda xk, bk: self.check_hitch_violation(xk[:4], bk))(
            xs_ilqr, b_ilqr
        )
        not_stopped = jnp.abs(xs_ilqr[-1, 4]) > self._ilqr_v_stop_tol
        obs_col_out = jnp.any(cols) | not_stopped
        hitch_out = jnp.any(hitches)
        return obs_col_out, hitch_out

    @partial(jax.jit, static_argnums=(0,))
    def shielded_rollout(self, q, q_proposed, cone_discount=1.0):
        """
        Shielded rollout for acceleration dynamics with optional tube tightening,
        exponentially discounted uncertainty cone, and Stage-2 iLQR backup.
        
        Logic:
        1. Stage 1: Fast braking rollout check (single-step if stopped, multi-step rollout if moving).
        2. Stage 2 (if enable_ilqr_backup): Only when Stage 1 reports unsafe, run fixed-iteration iLQR
           and verify with exact tightened collision & hitch checks.
        3. If safe -> return q_proposed; if unsafe -> apply backup braking step from q.
        """
        # Step 1: Use pre-computed proposed state (already computed via euler in step function)
        q_new = q_proposed
        cone_discount = jnp.asarray(cone_discount, dtype=jnp.float32)
        
        # Step 2: Stage-1 fast braking safety check
        v_new = q_new[4]
        v_cur = q[4]
        
        obstacle_collision, hitch_violation = jax.lax.cond(
            jnp.abs(v_new) <= self._v_threshold,
            self._check_safety_single_step,
            self._check_safety_with_rollout,
            (q_new, v_new, cone_discount)
        )

        # Stage-2 vectorized iLQR backup fallback (active only when opted in)
        if self.enable_ilqr_backup:
            stage1_unsafe = (
                (self.enable_shielded_rollout_collision & obstacle_collision)
                | (self.enable_shielded_rollout_hitch & hitch_violation)
            )
            obstacle_collision, hitch_violation = jax.lax.cond(
                stage1_unsafe,
                self._verify_ilqr_stage2,
                lambda _: (obstacle_collision, hitch_violation),
                (q_new, cone_discount),
            )
        
        # Step 4: Return q_new if safe, otherwise apply backup control for this step
        # Backup control aims to decelerate towards zero velocity and zero steering rate
        decel_sign = jnp.where(v_cur > self._v_threshold, -1.0, jnp.where(v_cur < -self._v_threshold, 1.0, 0.0))
        a_backup = jnp.clip(jnp.abs(v_cur/self.dt), 0, self.a_max)
        u_backup_scaled = jnp.array([decel_sign * a_backup, 0.0])
        q_backup = euler(self.tractor_trailer_dynamics, q, u_backup_scaled, self.dt)
        # If any violation and the corresponding shield flag is enabled, use backup-stepped state
        use_backup = (self.enable_shielded_rollout_collision & obstacle_collision) | \
                     (self.enable_shielded_rollout_hitch & hitch_violation)
        q_final = jnp.where(use_backup, q_backup, q_new)
        
        return q_final, obstacle_collision, hitch_violation

    @partial(jax.jit, static_argnums=(0,))
    def _check_safety_single_step(self, data):
        """Check safety for just the single step case"""
        if len(data) == 3:
            q_new, v_new, cone_discount = data
        else:
            q_new, v_new = data
            cone_discount = jnp.float32(1.0)
        obs_m = (
            jnp.maximum(jnp.float32(self._r_geom_floor), cone_discount * self._r_margin_step0)
            if self.enable_robust_shielding
            else 0.0
        )
        hitch_m = cone_discount * self._b_margin_step0 if self.enable_robust_shielding else 0.0
        obstacle_collision = self.check_obstacle_collision(
            q_new[:4], self.obs_circles, self.obs_rectangles, False, obs_m
        )
        hitch_violation = self.check_hitch_violation(q_new[:4], hitch_m)
        return obstacle_collision, hitch_violation

    @partial(jax.jit, static_argnums=(0,))
    def _rollout_step(self, carry, step_margins=None):
        """Single step of the rollout-to-stop process (JIT-optimized)"""
        q_curr, stopped, obs_collision_any, hitch_violation_any, u_stop = carry
        if step_margins is None:
            obs_m = 0.0
            hitch_m = 0.0
        else:
            obs_m, hitch_m = step_margins
        v_curr = q_curr[4]
        
        # Continue rollout if not stopped
        should_continue = jnp.abs(v_curr) > self._v_threshold
        q_next = jnp.where(should_continue, euler(self.tractor_trailer_dynamics, q_curr, u_stop, self._rollout_dt), q_curr)
        
        # Check safety at this step
        obs_collision_step = self.check_obstacle_collision(
            q_next[:4], self.obs_circles, self.obs_rectangles, False, obs_m
        )
        hitch_violation_step = self.check_hitch_violation(q_next[:4], hitch_m)
        
        # Accumulate any violations found during rollout
        obs_collision_any = obs_collision_any | obs_collision_step
        hitch_violation_any = hitch_violation_any | hitch_violation_step
        
        # Update stopped flag (using same threshold as rollout decision)
        stopped_next = stopped | (jnp.abs(q_next[4]) <= self._v_threshold)
        
        return (q_next, stopped_next, obs_collision_any, hitch_violation_any, u_stop), None

    @partial(jax.jit, static_argnums=(0,))
    def _rollout_step_robust(self, carry, step_margins):
        """Deadbeat braking + steering-centering rollout step at `_robust_rollout_dt` (pure JAX)."""
        q_curr, stopped, obs_collision_any, hitch_violation_any = carry
        obs_m, hitch_m = step_margins
        v_curr = q_curr[4]
        delta_curr = q_curr[5]
        dt_r = self._robust_rollout_dt

        should_continue = (~stopped) & (jnp.abs(v_curr) > self._v_threshold)
        a_cmd = jnp.clip(-v_curr / dt_r, -self.a_max, self.a_max)
        omega_cmd = jnp.clip(-delta_curr / dt_r, -self.omega_max, self.omega_max)
        u_brake = jnp.array([a_cmd, omega_cmd], dtype=q_curr.dtype)

        q_next = jnp.where(
            should_continue,
            euler(self.tractor_trailer_dynamics, q_curr, u_brake, dt_r),
            q_curr,
        )

        obs_collision_step = self.check_obstacle_collision(
            q_next[:4], self.obs_circles, self.obs_rectangles, False, obs_m
        )
        hitch_violation_step = self.check_hitch_violation(q_next[:4], hitch_m)

        obs_collision_any = obs_collision_any | (should_continue & obs_collision_step)
        hitch_violation_any = hitch_violation_any | (should_continue & hitch_violation_step)
        stopped_next = stopped | (jnp.abs(q_next[4]) <= self._v_threshold)
        return (q_next, stopped_next, obs_collision_any, hitch_violation_any), None

    @partial(jax.jit, static_argnums=(0,))
    def _check_safety_with_rollout(self, data):
        """Check safety during rollout until stop (for safety prediction)"""
        if len(data) == 3:
            q_new, v_new, cone_discount = data
        else:
            q_new, v_new = data
            cone_discount = jnp.float32(1.0)
        obs_m0 = (
            jnp.maximum(jnp.float32(self._r_geom_floor), cone_discount * self._r_margin_step0)
            if self.enable_robust_shielding
            else 0.0
        )
        hitch_m0 = cone_discount * self._b_margin_step0 if self.enable_robust_shielding else 0.0
        
        # Check safety of q_new first
        obstacle_collision_new = self.check_obstacle_collision(
            q_new[:4], self.obs_circles, self.obs_rectangles, False, obs_m0
        )
        hitch_violation_new = self.check_hitch_violation(q_new[:4], hitch_m0)
        
        if self.enable_robust_shielding:
            scan_margins = (
                jnp.maximum(jnp.float32(self._r_geom_floor), cone_discount * self._r_margin_rollout),
                cone_discount * self._b_margin_rollout,
            )
        else:
            # Nominal unshielded baseline: exact-dt deadbeat braking rollout with ZERO
            # safety margins (avoids the coarse _rollout_dt=1.0s Euler velocity-reversal bug
            # while keeping baseline strictly uninflated with r_tube=0, b_hitch=0).
            zeros = jnp.zeros(self._robust_max_rollout_steps, dtype=jnp.float32)
            scan_margins = (zeros, zeros)
        init_carry_rob = (q_new, False, obstacle_collision_new, hitch_violation_new)
        (q_final, _, obstacle_collision_any, hitch_violation_any), _ = jax.lax.scan(
            self._rollout_step_robust, init_carry_rob, scan_margins
        )
        
        return obstacle_collision_any, hitch_violation_any

    @partial(jax.jit, static_argnums=(0,))
    def project_to_safe_set(self, q_prop):
        """
        Project 6D proposed state to safe set using parent 4D projection functions.
        Only the first 4 elements (position/angle) are constrained for safety.
        """
        # Check if projection is enabled (via parent class)
        if not self.enable_projection:
            # If projection is disabled, just return the proposed state
            return q_prop
        
        # Extract first 4 elements (position/angle states)
        q_4d = q_prop[:4]
        
        # Project 4D state to safe set using parent function
        q_4d_safe = super().project_to_safe_set(q_4d)
        
        # Reconstruct 6D state by keeping velocity and steering unchanged
        q_safe = jnp.concatenate([q_4d_safe, q_prop[4:]])
        
        return q_safe

    @partial(jax.jit, static_argnums=(0,))
    def project_control_to_safe_set(self, q_current, u_original_normalized):
        """
        Project control input to safe set for 6D acceleration dynamics.
        Uses parent class method with first 4 elements (position and angles).
        """
        if not self.enable_projection:
            return u_original_normalized
            
        # Extract first 4 elements for kinematic projection
        q_kinematic = q_current[:4]
        
        # Use parent class projection method
        u_projected = super().project_control_to_safe_set(q_kinematic, u_original_normalized)
        
        return u_projected

    @partial(jax.jit, static_argnums=(0, 3))  # Make max_steps static
    def apply_guidance(self, q_proposed, step_size=0.05, max_steps=3):
        """
        Apply gradient descent guidance for 6D acceleration dynamics.
        Uses parent class method with first 4 elements (position and angles).
        """
        if not self.enable_guidance:
            return q_proposed
            
        # Extract first 4 elements for kinematic guidance
        q_kinematic = q_proposed[:4]
        
        # Apply guidance to kinematic state
        q_guided_kinematic = super().apply_guidance(q_kinematic, step_size, max_steps)
        
        # Reconstruct 6D state with guided kinematic part and unchanged velocity/steering
        q_guided = jnp.concatenate([q_guided_kinematic, q_proposed[4:]])
        
        return q_guided

    def get_preference_penalty(self, x, u):
        """
        Calculate preference penalty using parent method.
        Parent method handles both kinematic and acceleration dynamics.
        """
        return super().get_preference_penalty(x, u)

    def get_reward(self, q):
        """Calculate reward using parent method with 4D state slicing."""
        return super().get_reward(q[:4])
    
    def get_terminal_reward(self, q):
        """
        Calculate terminal reward using parent 4D position/heading reward plus optional
        proximity-gated terminal speed damping (`self.terminal_velocity_weight`, default 0.0).
        """
        r_base = super().get_terminal_reward(q[:4])
        if self.terminal_velocity_weight > 0.0:
            px, py, theta1, _ = q[:4]
            tractor_pos = jnp.array([px + self.l1 * jnp.cos(theta1), py + self.l1 * jnp.sin(theta1)])
            trailer_pos = self.get_trailer_position(q[:4])
            trailer_goal = self.get_trailer_position(self.xg[:4])
            use_tractor_tracking = (self.motion_preference == 1) | (self.motion_preference == 2)
            d_pos = jnp.where(
                use_tractor_tracking,
                jnp.linalg.norm(tractor_pos - self.xg[:2]),
                jnp.linalg.norm(trailer_pos - trailer_goal),
            )
            # Only damp speed near the goal (d_pos < ~4 m) so aisle speed is never penalized
            prox_gate = jnp.exp(-((d_pos / 3.0) ** 2))
            v_norm = jnp.clip(jnp.abs(q[4]) / jnp.maximum(self.v_max, 1e-4), 0.0, 1.0)
            w_v = jnp.clip(jnp.float32(self.terminal_velocity_weight), 0.0, 0.5)
            r_base = r_base * (1.0 - w_v * prox_gate * (v_norm ** 2))
        return r_base

    @property
    def action_size(self):
        return 2  # [a, omega]

    @property  
    def observation_size(self):
        return 6  # [px, py, theta1, theta2, v, delta]

    def generate_demonstration_trajectory(self, search_direction="horizontal", num_waypoints_max=4, motion_preference=0):
        """
        Generate demonstration trajectory for acceleration dynamics.
        Uses parent method for 4D trajectory, ignores velocity/steering for demonstration.
        """
        # Use parent method for 4D trajectory
        xref_4d = super().generate_demonstration_trajectory(search_direction, num_waypoints_max, motion_preference)
        
        # For acceleration dynamics, we only use position/angle states in demonstration
        # Store as 4D trajectory (consistent with user requirement)
        self.xref = xref_4d
        
        return self.xref

    def compute_demonstration_reward(self):
        """
        Compute demonstration reward using parent method.
        Reference trajectory is stored as 4D, so parent method works directly.
        """
        super().compute_demonstration_reward()

    def eval_xref_logpd(self, xs, motion_preference=None):
        """
        Evaluate log probability density with respect to reference trajectory.
        Extract first 4 elements from 6D state and use parent method.
        """
        # Extract only first 4 states (position/angle) for evaluation
        xs_4d = xs[:, :4]
        
        # Use parent method with 4D states
        return super().eval_xref_logpd(xs_4d, motion_preference) 