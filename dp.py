import numpy as np

n = 4
m = 0
mass=[1, 1]
l=[1.0, 1.0]
com=[0.5, 0.5]
friction=[1, 1]
gravity=9.81
I=[0.33, 0.33]
B = None

def init_acrobot():
    global m, B
    m = 1
    B = np.array([[0], [1]])

def init_double_pendulum():
    global m, B
    m = 2
    B = np.eye(m)

def mass_matrix(x):
    th = x[:2]
    m00 = I[0] + I[1] + mass[0]*com[0]**2.0 + mass[1]*(l[0]**2 + 2*l[0]*com[1]*np.cos(th[1]) + com[1]**2)
    m01 = I[1] + mass[1]*com[1]*(l[0]*np.cos(th[1]) + com[1])
    m10 = m01
    m11 = I[1] + mass[1]*com[1]**2
    return np.array([[m00, m01], [m10, m11]])

def coriolis_matrix(x):
    th = x[:2]
    dth = x[2:]
    C00 = -mass[1]*l[0]*com[1]*np.sin(th[1])*dth[1]
    C01 = -mass[1]*l[0]*com[1]*np.sin(th[1])*(dth[0] + dth[1])
    C10 = mass[1]*l[0]*com[1]*np.sin(th[1])*dth[0]
    C11 = 0
    return np.array([[C00, C01], [C10, C11]])

def gravity_vector(x):
    pos = x[:2]
    G0 = mass[0]*gravity*com[0]*np.sin(pos[0]) + mass[1]*gravity*(l[0]*np.sin(pos[0]) + com[1]*np.sin(pos[0]+pos[1]))
    G1 = mass[1]*gravity*com[1]*np.sin(pos[0]+pos[1])
    return -np.array([G0, G1])

def coulomb_vector(x):
    dth = x[2:]

    F = np.zeros(2)
    F[0] = friction[0] * dth[0]
    F[1] = friction[1] * dth[1]
    return F

def f(x, u):
    M = mass_matrix(x)
    C = coriolis_matrix(x)
    G = gravity_vector(x)
    F = coulomb_vector(x)
    Minv = np.linalg.inv(M)
    accn = Minv.dot(B @ u - C.dot(x[2:]) - F - G)
    return np.hstack([x[2:], accn])


def dfdx(x, u):
    df = np.zeros((4, 4))
    df[0, 2] = 1
    df[1, 3] = 1

    # Derivatives of the gravity vector
    dGdx1_0 = mass[0]*gravity*com[0]*np.cos(x[0]) + mass[1]*gravity*(l[0]*np.cos(x[0]) + com[1]*np.cos(x[0] + x[1]))
    dGdx1_1 = mass[1]*gravity*com[1]*np.cos(x[0] + x[1])
    dGdx1 = -np.array([dGdx1_0, dGdx1_1])
    dGdx2_0 = dGdx1_1
    dGdx2_1 = dGdx1_1
    dGdx2 = -np.array([dGdx2_0, dGdx2_1])

    # Derivatives of the Coriolis matrix
    dCdx2 = np.array([[-mass[1]*l[0]*com[1]*x[3]*np.cos(x[1]), -mass[1]*l[0]*com[1]*(x[2] + x[3])*np.cos(x[1])],
                      [mass[1]*l[0]*com[1]*x[2]*np.cos(x[1]), 0]])
    dCdx3 = np.array([[0, -mass[1]*l[0]*com[1]*np.sin(x[1])], [mass[1]*l[0]*com[1]*np.sin(x[1]), 0]])
    dCdx4 = np.array([[-mass[1]*l[0]*com[1]*np.sin(x[1]), -mass[1]*l[0]*com[1]*np.sin(x[1])],
                      [0, 0]])
    
    # Derivatives of the Coulomb vector
    dFdx3 = np.array([friction[0], 0])
    dFdx4 = np.array([0, friction[1]])

    # Derivatives of the mass matrix
    dMdx2 = np.array([[-2 * mass[1] * l[0] * com[1] * np.sin(x[1]), -mass[1] * l[0] * com[1] * np.sin(x[1])],
                      [-mass[1] * l[0] * com[1] * np.sin(x[1]), 0]]) 

    Minv = np.linalg.inv(mass_matrix(x))
    C = coriolis_matrix(x)
    G = gravity_vector(x)
    F = coulomb_vector(x)
    df[2:, 0] = -Minv.dot(dGdx1)
    df[2:, 1] = -(Minv @ dMdx2 @ Minv).dot(B @ u - G - C.dot(x[2:]) - F) - Minv.dot(dGdx2 + dCdx2.dot(x[2:]))
    df[2:, 2] = Minv.dot(-dCdx3.dot(x[2:]) - C[:, 0] - dFdx3)
    df[2:, 3] = Minv.dot(-dCdx4.dot(x[2:]) - C[:, 1] - dFdx4)

    return df

def dfdu(x, u):
    df = np.zeros((n, m))
    df[2:] = np.linalg.inv(mass_matrix(x)) @ B
    return df


if __name__ == '__main__':
    init_acrobot()

    t = 1e-4
    for i in range(1000):
        x = np.random.randn(n)
        u = np.random.randn(m)
        vx = np.random.randn(n)
        vu = np.random.randn(m)

        dfdx_num = (f(x + t*vx, u) - f(x - t*vx, u)) / t / 2
        dfdx_an = dfdx(x, u) @ vx
        dfdu_num = (f(x, u + t*vu) - f(x, u - t*vu)) / t / 2
        dfdu_an = dfdu(x, u) @ vu
        assert np.allclose(dfdx_num, dfdx_an, atol=5e-6, rtol=0), np.linalg.norm(dfdx_num - dfdx_an)
        assert np.allclose(dfdu_num, dfdu_an, atol=5e-6, rtol=0)