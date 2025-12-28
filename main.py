from acrobot import *
from solver import solve
from rk4 import *
from utils import solve_riccati
import matplotlib.pyplot as plt


if __name__ == '__main__':
    Q = np.diag([100, 100, 0.1, 0.1])
    R = np.diag([0.01, 0.01])
    x_ref = np.array([np.pi, 0, 0, 0])
    u_ref = np.zeros(m)
    q = - Q @ x_ref
    r = - R @ u_ref

    dt = 0.01
    h = lambda x, u: rk4(f, x, u, dt)
    dh = lambda x, u: drk4(f, dfdx, dfdu, x, u, n, dt)
    
    # Compute cost-to-go matrix
    N = 1000
    A_eq, B_eq = dh(x_ref, u_ref)
    _, _, _, _, _, P = solve_riccati([A_eq] * N, [B_eq] * N, [np.zeros(n)] * N, Q, R, Q, N)
    p = - P @ x_ref

    N = 100
    x_traj = [np.zeros(n) for t in range(N+1)]
    u_traj = [np.zeros(m) for t in range(N)]
    iter, J_hist = solve(x_traj, u_traj, [q] * N + [p], [r] * N, Q, R, P,
                         h, dh, n, m, N, 1, 1e-3, 1000)
    print(f"Iterations until convergence: {iter}.")

    x_plot = np.array(x_traj)
    u_plot = np.array(u_traj)  
    time_steps = np.arange(len(x_plot)) * dt
    time_steps_u = time_steps[:-1] # Torques are defined for N steps

    # --- 2. Create Combined Plot ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # Top Plot: Joint Angles (States 0 and 1)
    ax1.plot(time_steps, x_plot[:, 0], label=r'$\theta_1$ (Inner)', color='#1f77b4', lw=2)
    ax1.plot(time_steps, x_plot[:, 1], label=r'$\theta_2$ (Outer)', color='#ff7f0e', lw=2)
    ax1.axhline(np.pi, color='black', linestyle='--', alpha=0.3, label='Target ($\pi$)')
    ax1.set_ylabel('Angle (rad)')
    ax1.set_title('Double Pendulum Swing-Up: States and Inputs')
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle=':', alpha=0.6)

    # Middle Plot: Angular Velocities (States 2 and 3)
    ax2.plot(time_steps, x_plot[:, 2], label=r'$\dot{\theta}_1$', color='#1f77b4', linestyle='--')
    ax2.plot(time_steps, x_plot[:, 3], label=r'$\dot{\theta}_2$', color='#ff7f0e', linestyle='--')
    ax2.set_ylabel('Vel (rad/s)')
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle=':', alpha=0.6)

    # Bottom Plot: Control Torques
    ax3.step(time_steps_u, u_plot[:, 0], where='post', label='$u_1$', color='#2ca02c')
    ax3.step(time_steps_u, u_plot[:, 1], where='post', label='$u_2$', color='#d62728')
    ax3.set_ylabel('Torque (Nm)')
    ax3.set_xlabel('Time (s)')
    ax3.legend(loc='lower right')
    ax3.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig("figures/reference_trajectory.png")

    # Save trajectory as a numpy array
    np.savez("ref.npz", x=x_traj, u=u_traj)
    