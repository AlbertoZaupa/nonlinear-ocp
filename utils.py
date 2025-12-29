import numpy as np

def solve_riccati(A, B, w, Q, R, PN, N):
    K = [None] * N
    F = [None] * N
    S = [None] * N
    b_f = [None] * N
    b_p = [None] * N

    P = PN.copy()
    for t in range(N):
        k = N - 1 - t

        S_inv = R + B[k].T @ P @ B[k]
        PA = P @ A[k]
        K[k] = np.linalg.solve(S_inv, B[k].T @ PA)
        S[k] = np.linalg.inv(S_inv)
        F[k] = (A[k] - B[k] @ K[k]).T
        Pw = P @ w[k]
        b_f[k] = S[k] @ B[k].T @ Pw
        b_p[k] = F[k] @ Pw

        
        P = Q + PA.T @ F[k].T
        P = 0.5 * (P + P.T)

    return K, F, S, b_f, b_p, P

def solve_LQR(x0, A, B, w, K, F, S, b_f, b_p, q, r, n, m, N):
    x = [None] * (N+1)
    x[0] = x0.copy()
    u = [-b_f[t].copy() for t in range(N)]

    p = q[-1]
    for t in range(N):
        k = N - 1 - t
        u[k] -= S[k] @ (r[k] + B[k].T @ p)
        p = F[k] @ p - K[k].T @ r[k] + q[k] + b_p[k]

    for t in range(N):
        u[t] -= K[t] @ x[t]
        x[t+1] = A[t] @ x[t] + B[t] @ u[t] + w[t]

    return x, u

def compute_cost2go(x_ref, u_ref, dh, Q, R, N=1000):
    A_eq, B_eq = dh(x_ref, u_ref)
    d = [np.zeros(A_eq.shape[0])] * N
    A = [A_eq] * N
    B = [B_eq] * N
    _, _, _, _, _, P = solve_riccati(A, B, d, Q, R, Q, N)
    return P

def wrap_angle(th):
    if th > 0:
        while th > np.pi: th -= 2 * np.pi
    else:
        while th < -np.pi: th += 2 * np.pi
    return th