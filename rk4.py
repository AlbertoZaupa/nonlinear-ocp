import numpy as np

def rk4(f, x, u, dt):
    k1 = dt * f(x, u)
    k2 = dt * f(x + k1/2, u)
    k3 = dt * f(x + k2/2, u)
    k4 = dt * f(x + k3, u)
    
    return x + (k1 + 2*k2 + 2*k3 + k4) / 6

def drk4(f, dfdx, dfdu, x, u, n, dt):
    k1 = dt * f(x, u)
    k2 = dt * f(x + k1/2, u)
    k3 = dt * f(x + k2/2, u)

    dk1dx = dt * dfdx(x, u)
    dk2dx = dt * dfdx(x + k1/2, u) @ (np.eye(n) + dk1dx/2)
    dk3dx = dt * dfdx(x + k2/2, u) @ (np.eye(n) + dk2dx/2)
    dk4dx = dt * dfdx(x + k3, u) @ (np.eye(n) + dk3dx)

    dk1du = dt * dfdu(x, u)
    dk2du = dt / 2 * dfdx(x + k1/2, u) @ dk1du + dt * dfdu(x + k1/2, u)
    dk3du = dt / 2 * dfdx(x + k2/2, u) @ dk2du + dt * dfdu(x + k2/2, u)
    dk4du = dt * dfdx(x + k3, u) @ dk3du + dt * dfdu(x + k3, u)

    # Recall x+ = x + (k1 + 2*k2 + 2*k3 + k4) / 6
    dhdx = np.eye(n) + (dk1dx + 2*dk2dx + 2*dk3dx + dk4dx) / 6
    dhdu = (dk1du + 2*dk2du + 2*dk3du + dk4du) / 6

    return dhdx, dhdu


if __name__ == '__main__':
    import dp
    dp.init_acrobot()

    dt = 0.01
    h = lambda x, u: rk4(dp.f, x, u, dt)
    dh = lambda x, u: drk4(dp.f, dp.dfdx, dp.dfdu, x, u, dp.n, dt)

    t = 1e-4
    for i in range(1000):
        x = np.random.randn(dp.n)
        u = np.random.randn(dp.m)
        vx = np.random.randn(dp.n)
        vu = np.random.randn(dp.m)

        dhdx_num = (h(x + t*vx, u) - h(x - t*vx, u)) / t / 2
        dhdu_num = (h(x, u + t*vu) - h(x, u - t*vu)) / t / 2
        Jx, Ju = dh(x, u)
        dhdx_an, dhdu_an = Jx @ vx, Ju @ vu
        assert np.allclose(dhdx_num, dhdx_an, atol=5e-6, rtol=0), np.linalg.norm(dhdx_num - dhdx_an)
        assert np.allclose(dhdu_num, dhdu_an, atol=5e-6, rtol=0)