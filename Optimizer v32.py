import numpy as np
from numpy import sin, cos
from scipy.optimize import minimize, Bounds
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# JAX imports for autograd
import jax
import jax.numpy as jnp

# ------------------------------------------------------------------
# 1. Forward Kinematics & Jacobian
# ------------------------------------------------------------------

def forward_kinematics(theta, L):
    """Compute end-effector (EE) position given joint angles."""
    angles = np.cumsum(theta)
    x = np.sum(L * cos(angles))
    y = np.sum(L * sin(angles))
    return np.array([x, y])

def jacobian(theta, L):
    """Compute 2xN Jacobian for end-effector position w.r.t. joint angles."""
    angles = np.cumsum(theta)
    s, c = sin(angles), cos(angles)
    Px = (-L * s)[::-1].cumsum()[::-1]
    Py = ( L * c)[::-1].cumsum()[::-1]
    return np.vstack([Px, Py])  # shape: (2, n)

# ------------------------------------------------------------------
# 2. Trajectory Cost Function (JAX version for gradient)
# ------------------------------------------------------------------

def trajectory_cost_jax(theta_seq, L, alpha=1.0, beta=0.0, dt=1.0):
    """JAX-compatible cost function."""
    dtheta = jnp.diff(theta_seq, axis=0)
    J_all = jnp.array([jax_jacobian(th, L) for th in theta_seq])  # shape: (T, 2, n)

    # Estimate Cartesian path length via Jacobian projections
    cart_step = (
        jnp.linalg.norm(jnp.einsum('tij,tj->ti', J_all[:-1], dtheta), axis=1) +
        jnp.linalg.norm(jnp.einsum('tij,tj->ti', J_all[1:],  dtheta), axis=1)
    )
    J_length = 0.5 * cart_step.sum()

    # Joint speed energy
    v = jnp.linalg.norm(dtheta, axis=1) ** 2
    J_energy = (v[:-1] + v[1:]).sum() / (2 * dt) + v[-1] / dt if len(v) > 1 else v[0] / dt

    return alpha * J_length + beta * J_energy

# JAX version of Jacobian
def jax_jacobian(theta, L):
    angles = jnp.cumsum(theta)
    s, c = jnp.sin(angles), jnp.cos(angles)
    Px = (-L * s)[::-1].cumsum()[::-1]
    Py = ( L * c)[::-1].cumsum()[::-1]
    return jnp.vstack([Px, Py])

# Cost wrapper for optimizer
def cost_wrapper_jax(x_flat, theta0, thetaN, L, alpha, beta, dt, N, n):
    theta_mid = x_flat.reshape(N - 1, n)
    theta_full = jnp.vstack([theta0, theta_mid, thetaN])
    return trajectory_cost_jax(theta_full, L, alpha, beta, dt)

# Precompute gradient function
jax_grad_fn = jax.grad(cost_wrapper_jax)

# ------------------------------------------------------------------
# 3. Trajectory Optimization using JAX gradients
# ------------------------------------------------------------------

def optimise_trajectory(theta0, thetaN, L, N=80, alpha=1.0, beta=0.0):
    """
    Optimise a joint-space trajectory from theta0 to thetaN using L-BFGS-B + JAX gradient.
    """
    n = len(theta0)
    dt = 1.0 / N
    theta_lin = np.linspace(theta0, thetaN, N + 1)
    x0 = theta_lin[1:-1].ravel()

    bounds = Bounds(-np.pi * np.ones_like(x0), np.pi * np.ones_like(x0))

    def cost_wrapper(x_flat):
        return float(cost_wrapper_jax(jnp.array(x_flat), theta0, thetaN, L, alpha, beta, dt, N, n))

    def grad_wrapper(x_flat):
        grad_val = jax_grad_fn(jnp.array(x_flat), theta0, thetaN, L, alpha, beta, dt, N, n)
        return np.array(grad_val)

    res = minimize(cost_wrapper, x0, method="L-BFGS-B", jac=grad_wrapper, bounds=bounds,
                   options=dict(maxiter=300, ftol=1e-5, maxfun=100000, disp=True))

    theta_opt = np.vstack([theta0, res.x.reshape(N - 1, n), thetaN])

    # Compute cost components (using original NumPy version)
    J_total  = trajectory_cost(theta_opt, L, alpha=alpha, beta=beta, dt=dt)
    J_dist   = trajectory_cost(theta_opt, L, alpha=1.0, beta=0.0, dt=dt)
    J_energy = trajectory_cost(theta_opt, L, alpha=0.0, beta=1.0, dt=dt)

    cost_dict = dict(total=J_total, distance=J_dist, energy=J_energy)
    return theta_opt, res, cost_dict

# ------------------------------------------------------------------
# Original NumPy cost function for final evaluation
# ------------------------------------------------------------------

def trajectory_cost(theta_seq, L, alpha=1.0, beta=0.0, dt=1.0):
    dtheta = np.diff(theta_seq, axis=0)
    J_all = np.array([jacobian(th, L) for th in theta_seq])
    cart_step = (
        np.linalg.norm(np.einsum('tij,tj->ti', J_all[:-1], dtheta), axis=1) +
        np.linalg.norm(np.einsum('tij,tj->ti', J_all[1:],  dtheta), axis=1)
    )
    J_length = 0.5 * cart_step.sum()
    v = np.linalg.norm(dtheta, axis=1) ** 2
    J_energy = (v[:-1] + v[1:]).sum() / (2 * dt) + v[-1] / dt if len(v) > 1 else v[0] / dt
    return alpha * J_length + beta * J_energy

# ------------------------------------------------------------------
# 4. Animation (unchanged)
# ------------------------------------------------------------------

def animate(theta_path, L, costs=None, dt=1.0):
    def fk_points(theta):
        angles = np.cumsum(theta)
        x = np.cumsum(np.concatenate([[0.0], L * cos(angles)]))
        y = np.cumsum(np.concatenate([[0.0], L * sin(angles)]))
        return x, y

    ee_pos = np.array([forward_kinematics(th, L) for th in theta_path])
    dtheta = np.diff(theta_path, axis=0)
    joint_velocities = np.vstack([np.zeros_like(dtheta[0]), dtheta / dt])
    cartesian_velocities = np.array([
        jacobian(theta_path[i], L) @ joint_velocities[i]
        for i in range(len(theta_path))
    ])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal')
    lim = L.sum() + 0.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_title("Optimised Planar Arm Trajectory")

    ax.plot(ee_pos[:, 0], ee_pos[:, 1], 'r--', lw=1.5)
    line, = ax.plot([], [], 'o-', lw=3)

    text_vel = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                       fontsize=10, verticalalignment='top')

    if costs:
        ax.text(0.02, 0.02,
                f"Total Cost:   {costs['total']:.3f}\n"
                f"Distance:     {costs['distance']:.3f}\n"
                f"Energy:       {costs['energy']:.3f}",
                transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

    velocity_arrow = ax.arrow(0, 0, 0, 0, head_width=0.05,
                              head_length=0.1, fc='blue', ec='blue', linewidth=2)

    def update(frame):
        nonlocal velocity_arrow
        x, y = fk_points(theta_path[frame])
        joint_v = joint_velocities[frame]
        cart_v = cartesian_velocities[frame]
        line.set_data(x, y)
        vel_text = "Joint Velocities:\n" + "\n".join(
            [f"ω{j+1}: {joint_v[j]: .3f} rad/s" for j in range(len(joint_v))]
        )
        vel_text += f"\n\nEE Velocity:\nVx: {cart_v[0]: .3f} m/s\nVy: {cart_v[1]: .3f} m/s"
        text_vel.set_text(vel_text)
        velocity_arrow.remove()
        scale = 10
        velocity_arrow = ax.arrow(x[-1], y[-1],
                                  scale * cart_v[0], scale * cart_v[1],
                                  head_width=0.05, head_length=0.1,
                                  fc='blue', ec='blue', linewidth=2)
        return line, text_vel, velocity_arrow

    anim = FuncAnimation(fig, update, frames=len(theta_path), blit=False, interval=30)
    plt.show()

# ------------------------------------------------------------------
# 5. Demo Run
# ------------------------------------------------------------------

if __name__ == "__main__":
    L = np.array([1.7, 1.0, 0.8, 0.3])
    theta_start = np.array([0.0, 0.0, 0., 0.0])
    theta_goal  = np.array([2, -2.5, 0.8, 0.4])

    N = 80
    alpha = 0
    beta  = 1

    theta_path, info, costs = optimise_trajectory(theta_start, theta_goal, L, N, alpha, beta)

    print("\nOptimization success:", info.success)
    print("Final total cost (weighted):", costs['total'])
    print("Distance cost:", costs['distance'])
    print("Energy cost:", costs['energy'])
    print("First 3 waypoints:\n", theta_path[:3])
    print("Last 3 waypoints:\n",  theta_path[-3:])

    animate(theta_path, L, costs)
