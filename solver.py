from utils import *


def solve(x_traj, u_traj, q, r, Q, R, P, h, dh, n, m, N, gamma, tol, max_iter, verbose=True):
    iter = max_iter
    dx0 = np.zeros(n)
    J_hist = [evaluate_objective(x_traj, u_traj, Q, R, P, q, r, n, m, N)]

    for k in range(1, max_iter+1):
        A, B, d = linearize(x_traj, u_traj, h, dh, n, m, N)
        K, F, S, b_f, b_p, _ = solve_riccati(A, B, d, Q, R, P, N)
        q_sub, r_sub = compute_subproblem_ref(x_traj, u_traj, q, r, Q, R, P, n, m, N)
        dx, du = solve_LQR(dx0, A, B, d, K, F, S, b_f, b_p, q_sub, r_sub, n, m, N)
        take_step(x_traj, u_traj, dx, du, N, gamma)
        project(x_traj, u_traj, h, N)
        
        J_eval = evaluate_objective(x_traj, u_traj, Q, R, P, q, r, n, m, N)
        if verbose: print(f"Iteration {k}, J = {J_eval:.3f}")
        if abs(J_eval - J_hist[-1]) < tol:
            iter = k
            break
        J_hist.append(J_eval)

    return iter, J_hist

def evaluate_objective(x_traj, u_traj, Q, R, P, q, r, n, m, N):
    """
    Computes the total cost of the current trajectory:
    J = 0.5 * x[N]'*P*x[N] + q[N]'*x[N] + sum_{t=0}^{N-1} [0.5*x[t]'*Q*x[t] + q[t]'*x[t] + 0.5*u[t]'*R*u[t] + r[t]'*u[t]]
    """
    total_cost = 0.0
    
    # Stage costs
    for t in range(N):
        total_cost += 0.5 * x_traj[t].T @ Q @ x_traj[t] + q[t].T @ x_traj[t]
        total_cost += 0.5 * u_traj[t].T @ R @ u_traj[t] + r[t].T @ u_traj[t]
        
    # Terminal cost
    total_cost += 0.5 * x_traj[N].T @ P @ x_traj[N] + q[N].T @ x_traj[N]
    
    return total_cost

def linearize(x_traj, u_traj, h, dh, n, m, N):
    """
    Linearizes the dynamics around the current trajectory.
    dx[t+1] = A[t]dx[t] + B[t]du[t] + d[t]
    where d[t] is the 'defect' or 'gap': h(x[t], u[t]) - x[t+1]
    """
    A_list = []
    B_list = []
    d_list = []
    
    for t in range(N):
        # dh returns (df/dx, df/du) at the current point
        A_t, B_t = dh(x_traj[t], u_traj[t])
        
        # d_t captures the dynamics mismatch (the "gap")
        # In a standard iLQR, if the trajectory is feasible, d_t = 0
        d_t = h(x_traj[t], u_traj[t]) - x_traj[t+1]
        
        A_list.append(A_t)
        B_list.append(B_t)
        d_list.append(d_t)
        
    return A_list, B_list, d_list

def compute_subproblem_ref(x_traj, u_traj, q, r, Q, R, P, n, m, N):
    """
    Computes the linear terms for the LQR subproblem.
    The subproblem objective is defined over dx and du.
    The new linear terms (q_sub, r_sub) come from the gradient of the original 
    objective evaluated at the current trajectory.
    """
    q_sub = []
    r_sub = []
    
    for t in range(N):
        # Gradient w.r.t x: Q*x + q
        q_sub.append(Q @ x_traj[t] + q[t])
        # Gradient w.r.t u: R*u + r
        r_sub.append(R @ u_traj[t] + r[t])
        
    # Terminal gradient: P*x_N + q_N
    q_sub.append(P @ x_traj[N] + q[N])
    
    return q_sub, r_sub

def take_step(x_traj, u_traj, dx, du, N, gamma):
    """
    Updates the optimization variables: z = z + gamma * dz
    Note: x_traj[0] is typically fixed by the initial condition, so dx[0] should be 0.
    """
    for t in range(N):
        x_traj[t] += gamma * dx[t]
        u_traj[t] += gamma * du[t]
    
    x_traj[N] += gamma * dx[N]

def project(x_traj, u_traj, h, N):
    """
    Ensures the trajectory is dynamically feasible (Image on the manifold).
    Keeps u_traj as is and re-simulates the states x_traj starting from x_traj[0].
    """
    # x_traj[0] is assumed to be the given initial condition
    for t in range(N):
        x_traj[t+1] = h(x_traj[t], u_traj[t])