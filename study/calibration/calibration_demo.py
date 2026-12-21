import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

def homography(X, u):
    """평면 점 X(N,2)와 픽셀 u(N,2) 사이의 homography (정규화 DLT)"""
    def norm(p):
        m, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    Tx, Tu = norm(X), norm(u)
    a, b = np.c_[X, np.ones(len(X))] @ Tx.T, np.c_[u, np.ones(len(u))] @ Tu.T
    O = np.zeros_like(a)
    A = np.r_[np.c_[a, O, -b[:, :1] * a], np.c_[O, a, -b[:, 1:2] * a]]
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    return np.linalg.inv(Tu) @ H @ Tx

def intrinsics(Hs):
    """homography 여러 개에서 K를 닫힌 형태로 계산 (Zhang)"""
    def v(H, i, j):
        a, b = H[:, i], H[:, j]
        return [a[0]*b[0], a[0]*b[1] + a[1]*b[0], a[1]*b[1],
                a[2]*b[0] + a[0]*b[2], a[2]*b[1] + a[1]*b[2], a[2]*b[2]]
    S = np.diag([1e-3, 1e-3, 1])                    # 수치 안정을 위한 픽셀 스케일
    V = []
    for H in Hs:
        H = S @ H
        H = H / np.linalg.norm(H)
        V += [v(H, 0, 1), np.subtract(v(H, 0, 0), v(H, 1, 1))]
    b = np.linalg.svd(np.array(V))[2][-1]
    Bm = np.array([[b[0], b[1], b[3]], [b[1], b[2], b[4]], [b[3], b[4], b[5]]])
    L = np.linalg.cholesky(Bm * np.sign(Bm[0, 0]))  # B = K^-T K^-1
    K = np.linalg.inv(S) @ np.linalg.inv(L).T
    return K / K[2, 2]

def pose(K, H):
    M = np.linalg.inv(K) @ H
    M = M / np.linalg.norm(M[:, 0]) * np.sign(M[2, 2])
    R = np.c_[M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])]
    U, _, Vt = np.linalg.svd(R)
    return Rotation.from_matrix(U @ Vt).as_rotvec(), M[:, 2]

def project(p, X, rv, t):                           # p = fx, fy, cx, cy, k1, k2
    Xc = Rotation.from_rotvec(rv).apply(np.c_[X, np.zeros(len(X))]) + t
    x = Xc[:, :2] / Xc[:, 2:]
    r2 = (x ** 2).sum(1, keepdims=True)
    return x * (1 + p[4] * r2 + p[5] * r2 ** 2) * p[:2] + p[2:4]

def calibrate(X, us):
    Hs = [homography(X, u) for u in us]
    K = intrinsics(Hs)
    poses = [np.r_[pose(K, H)] for H in Hs]
    x0 = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0, 0, np.ravel(poses)]
    f = lambda x: np.concatenate([(project(x[:6], X, q[:3], q[3:]) - u).ravel()
                                  for q, u in zip(x[6:].reshape(-1, 6), us)])
    sol = least_squares(f, x0, x_scale="jac", method="lm")
    J, dof = sol.jac, len(sol.fun) - len(x0)
    std = np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * (sol.fun ** 2).sum() / dof)
    rms = np.sqrt((sol.fun.reshape(-1, 2) ** 2).sum(1).mean())
    return K, sol.x[:6], std[:6], rms

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    board = np.stack(np.meshgrid(np.arange(9), np.arange(6)), -1).reshape(-1, 2) * 0.03
    gt = np.array([800, 790, 640, 360, -0.25, 0.08])
    us = []
    for _ in range(15):                             # 기울인 보드 15장, 모서리 노이즈 0.2 px
        rv = rng.uniform(-0.6, 0.6, 3)
        t = np.array([rng.uniform(-.2, .2), rng.uniform(-.1, .1), rng.uniform(.4, .7)])
        t = t - Rotation.from_rotvec(rv).apply([0.12, 0.075, 0])
        us.append(project(gt, board, rv, t) + rng.normal(0, 0.2, (54, 2)))
    K0, p, std, rms = calibrate(board, us)
    print("초기값   fx fy cx cy:", K0[[0, 1, 0, 1], [0, 1, 2, 2]].round(1))
    for n, g, e, s in zip(["fx", "fy", "cx", "cy", "k1", "k2"], gt, p, std):
        print(f"{n}: 정답 {g:8.3f}  추정 {e:8.3f}  표준편차 {s:.3f}")
    print(f"reprojection error RMS: {rms:.3f} px")
