import dp
from solver import solve
from rk4 import *
from utils import compute_cost2go, wrap_angle
import matplotlib.pyplot as plt

def load_trajectory(file_path, Q, P):
    data = np.load(file_path)
    x_ref = data['x']
    N = x_ref.shape[0] - 1

    q = [- Q @ x_ref[i, :] for i in range(N)] + [- P @ x_ref[N, :]]
    r = [np.zeros(dp.m) for i in range(N)]
    return q, r, x_ref

def main_reference_generation():
    print("Running reference generation ...")
    dp.init_double_pendulum()

    N = 500
    Q = np.diag([100, 10, 0.01, 0.01])
    R = 1 * np.eye(dp.m)
    x_ref = np.array([np.pi, 0, 0, 0])
    u_ref = np.zeros(dp.m)
    q = - Q @ x_ref
    r = - R @ u_ref

    dt = 0.02
    h = lambda x, u: rk4(dp.f, x, u, dt)
    dh = lambda x, u: drk4(dp.f, dp.dfdx, dp.dfdu, x, u, dp.n, dt)
    
    P = compute_cost2go(x_ref, u_ref, dh, Q, R)
    p = - P @ x_ref

    x_traj = [np.zeros(dp.n) for t in range(N+1)]
    u_traj = [np.zeros(dp.m) for t in range(N)]
    iter, J_hist = solve(x_traj, u_traj, [q] * N + [p], [r] * N, Q, R, P,
                         h, dh, dp.n, dp.m, N, 1, 1e-3, 1000)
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
    print()

def main_acrobot_ocp():
    print("Running the Nonlinear OCP solver on the acrobot.")
    dp.init_acrobot()

    N = 500
    Q = np.diag([100, 10, 0.01, 0.01])
    R = 1 * np.eye(dp.m)

    dt = 0.02
    h = lambda x, u: rk4(dp.f, x, u, dt)
    dh = lambda x, u: drk4(dp.f, dp.dfdx, dp.dfdu, x, u, dp.n, dt)
    
    q, r, x_ref_traj = load_trajectory('ref.npz', Q, Q)
    #q = [-Q @ np.array([np.pi, 0, 0, 0]) for i in range(N+1)]
    #r = [np.zeros(dp.m) for i in range(N)]

    x_traj = [np.zeros(dp.n) for t in range(N+1)]
    u_traj = [np.zeros(dp.m) for t in range(N)]
    iter, J_hist = solve(x_traj, u_traj, q, r, Q, R, Q,
                         h, dh, dp.n, dp.m, N, 1, 1e-3, 1000)
    print(f"Iterations until convergence: {iter}.")

    x_plot = np.array(x_traj)
    u_plot = np.array(u_traj)  
    time_steps = np.arange(len(x_plot)) * dt
    time_steps_u = time_steps[:-1] # Torques are defined for N steps

    # --- 2. Create Combined Plot ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # Top Plot: Joint Angles (States 0 and 1)
    ax1.plot(time_steps, x_plot[:, 0], label=r'$\theta_1$', color='#1f77b4', lw=2)
    ax1.plot(time_steps, x_ref_traj[:, 0], label=r'$\bar{\theta}_1$', color='#1f77b4', linestyle='--', lw=1)
    ax1.plot(time_steps, x_plot[:, 1], label=r'$\theta_2$', color='#ff7f0e', lw=2)
    ax1.plot(time_steps, x_ref_traj[:, 1], label=r'$\bar{\theta}_2$', color='#ff7f0e', linestyle='--', lw=1)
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
    ax3.set_ylabel('Torque (Nm)')
    ax3.set_xlabel('Time (s)')
    ax3.legend(loc='lower right')
    ax3.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig("figures/acrobot_ocp.png")
    print()


def main_acrobot_mpc():
    print("Running the MPC controller on the Acrobot.")
    dp.init_acrobot()

    N = 100
    Q = np.diag([100, 10, 0.01, 0.01])
    R = 1 * np.eye(dp.m)
    q = [- Q @ np.array([np.pi, 0, 0, 0]) for i in range(N+1)]
    r = [np.zeros(dp.m) for i in range(N)]

    dt = 0.02
    h = lambda x, u: rk4(dp.f, x, u, dt)
    dh = lambda x, u: drk4(dp.f, dp.dfdx, dp.dfdu, x, u, dp.n, dt)

    x0 = np.zeros(dp.n)
    x_guess = [x0.copy() for t in range(N+1)]
    u_guess = [np.zeros(dp.m) for t in range(N)]
    nsteps = 500
    x_hist = np.zeros((nsteps, dp.n))
    u_hist = np.zeros((nsteps, dp.m))
    for t in range(nsteps):
        print(f"Timestep {t+1} of {nsteps}.")

        x_hist[t, :] = x0.copy()
        solve(x_guess, u_guess, q, r, Q, R, Q, h, dh, dp.n, dp.m, N, 
              1.0, 1e-3, 1, verbose=False)
        x0 = h(x0, u_guess[0])
        u_hist[t, :] = u_guess[0].copy()

        x_guess.append(h(x_guess[-1], u_guess[-1]))
        u_guess.append(u_guess[-1].copy())
        x_guess = x_guess[1:]
        u_guess = u_guess[1:]
    
    time_steps = np.arange(nsteps) * dt
    
    # --- 2. Create Combined Plot ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # Top Plot: Joint Angles (States 0 and 1)
    ax1.plot(time_steps, x_hist[:, 0], label=r'$\theta_1$', color='#1f77b4', lw=2)
    ax1.plot(time_steps, x_hist[:, 1], label=r'$\theta_2$', color='#ff7f0e', lw=2)
    ax1.axhline(np.pi, color='black', linestyle='--', alpha=0.3, label='Target ($\pi$)')
    ax1.set_ylabel('Angle (rad)')
    ax1.set_title('Double Pendulum Swing-Up: States and Inputs')
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle=':', alpha=0.6)

    # Middle Plot: Angular Velocities (States 2 and 3)
    ax2.plot(time_steps, x_hist[:, 2], label=r'$\dot{\theta}_1$', color='#1f77b4', linestyle='--')
    ax2.plot(time_steps, x_hist[:, 3], label=r'$\dot{\theta}_2$', color='#ff7f0e', linestyle='--')
    ax2.set_ylabel('Vel (rad/s)')
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle=':', alpha=0.6)

    # Bottom Plot: Control Torques
    ax3.step(time_steps, u_hist[:, 0], where='post', label='$u_1$', color='#2ca02c')
    ax3.set_ylabel('Torque (Nm)')
    ax3.set_xlabel('Time (s)')
    ax3.legend(loc='lower right')
    ax3.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig("figures/acrobot_mpc.png")
    print()

if __name__ == '__main__':
    main_reference_generation()
    main_acrobot_ocp()
    main_acrobot_mpc()