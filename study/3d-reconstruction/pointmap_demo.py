import numpy as np
from scipy.spatial import cKDTree

W, H, f = 64, 48, 60.0
u, v = np.meshgrid(np.arange(W) - (W - 1) / 2, np.arange(H) - (H - 1) / 2)
rays = np.stack([u / f, v / f, np.ones_like(u)], -1).reshape(-1, 3)

def pointmap(R, C):
    """방 내부를 보는 카메라(c2w 회전 R, 위치 C)의 월드 좌표 pointmap"""
    d = rays @ R.T
    lo, hi = np.array([-3, -1.6, -2.5]), np.array([3, 1.4, 6.0])
    t = np.where(d > 0, (hi - C) / np.where(d == 0, 1e-12, d), (lo - C) / np.where(d == 0, 1e-12, d))
    return C + d * t.min(1, keepdims=True)

def focal(X, iters=20):
    """Weiszfeld 반복으로 focal length 추정"""
    p = np.c_[u.ravel(), v.ravel()]
    q = X[:, :2] / X[:, 2:]
    w = np.ones(len(X))
    for _ in range(iters):
        f = (w * (p * q).sum(1)).sum() / (w * (q * q).sum(1)).sum()
        w = 1 / np.maximum(np.linalg.norm(p - f * q, axis=1), 1e-6)
    return f

def procrustes(A, B):
    """B = s R A + t 를 만족하는 닮음변환 (Umeyama)"""
    a, b = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - b).T @ (A - a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / ((A - a) ** 2).sum()
    return s, R, b - s * R @ a

# 카메라 1은 월드 원점, 카메라 2는 오른쪽으로 1.2 이동 후 -25도 회전
a = np.deg2rad(-25)
R2 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
C2 = np.array([1.2, 0, 0.3])
X1, X2 = pointmap(np.eye(3), np.zeros(3)), pointmap(R2, C2)

noise = lambda X: X + np.random.default_rng(0).normal(0, 0.005, X.shape)
X11, X21 = noise(X1), noise(X2)                 # 쌍 (1,2)의 출력: 카메라 1 좌표
X12 = noise((X1 - C2) @ R2) * 0.7               # 쌍 (2,1)의 출력: 카메라 2 좌표, 다른 스케일

print("focal length:", round(focal(X11), 2))

s, R, t = procrustes(X11, X12)                  # 카메라 1 -> 카메라 2
err = np.rad2deg(np.arccos(np.clip((np.trace(R @ R2) - 1) / 2, -1, 1)))
print(f"스케일: {s:.3f}, 회전 오차: {err:.3f}도, 카메라 2 위치: {(-R.T @ t / s).round(3)}")

d12, n12 = cKDTree(X21).query(X11)
_, n21 = cKDTree(X11).query(X21)
mutual = (n21[n12] == np.arange(len(X11))) & (d12 < 0.1)
proj = (X1[mutual] - C2) @ R2                   # 정답 대응 위치
gt = proj[:, :2] / proj[:, 2:] * f
px = np.c_[u.ravel(), v.ravel()][n12[mutual]]
print(f"correspondence: {mutual.sum()}개, 중앙값 오차: {np.median(np.linalg.norm(px - gt, axis=1)):.2f} px")
