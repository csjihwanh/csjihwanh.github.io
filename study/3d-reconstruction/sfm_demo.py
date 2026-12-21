import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

rng = np.random.default_rng(0)
K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1.0]])
N_CAM, N_PT = 8, 300

def project(poses, X, cam, pt):
    """poses: (C,6) = (rotvec, t), world-to-camera"""
    R = np.array([cv2.Rodrigues(p[:3])[0] for p in poses])
    Xc = np.einsum("nij,nj->ni", R[cam], X[pt]) + poses[cam, 3:]
    return Xc[:, :2] / Xc[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]

def center(p):
    return -cv2.Rodrigues(p[:3])[0].T @ p[3:]

# 1. 합성 장면: 물체 주위를 도는 카메라 8대, 관측 노이즈 0.5 px
X_gt = rng.uniform(-1, 1, (N_PT, 3))
gt = np.zeros((N_CAM, 6))
for i, a in enumerate(np.linspace(-0.7, 0.7, N_CAM)):
    C = np.array([5 * np.sin(a), -0.5, -5 * np.cos(a)])
    z = -C / np.linalg.norm(C)
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    gt[i] = np.r_[cv2.Rodrigues(R)[0].ravel(), -R @ C]
cam, pt = np.repeat(np.arange(N_CAM), N_PT), np.tile(np.arange(N_PT), N_CAM)
uv = project(gt, X_gt, cam, pt) + rng.normal(0, 0.5, (len(cam), 2))
bad = rng.random(len(uv)) < 0.1                     # 잘못된 매칭 10%
uv[bad] = rng.uniform([0, 0], [1280, 720], (bad.sum(), 2))
obs = uv.reshape(N_CAM, N_PT, 2)

# 2. 초기화: 이미지 두 장에서 essential matrix와 relative pose
i0, i1 = 0, 3
E, m = cv2.findEssentialMat(obs[i0], obs[i1], K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
_, R, t, m = cv2.recoverPose(E, obs[i0], obs[i1], K, mask=m)
print(f"초기 쌍 ({i0},{i1}) inlier: {(m > 0).sum()} / {N_PT}")
poses = {i0: np.zeros(6), i1: np.r_[cv2.Rodrigues(R)[0].ravel(), t.ravel()]}

def triangulate(j, cams):
    """점 j를 등록된 카메라로 triangulate(DLT)하고 reprojection error로 outlier 제거"""
    cams = list(cams)
    while len(cams) >= 2:
        A = []
        for c in cams:
            P = K @ np.c_[cv2.Rodrigues(poses[c][:3])[0], poses[c][3:]]
            u, v = obs[c, j]
            A += [u * P[2] - P[0], v * P[2] - P[1]]
        X = np.linalg.svd(np.array(A))[2][-1]
        X = X[:3] / X[3]
        e = [np.linalg.norm(project(poses[c][None], X[None], [0], [0])[0] - obs[c, j]) for c in cams]
        if max(e) < 4:
            return X, cams
        cams.pop(int(np.argmax(e)))
    return None, []

points = {}
for j in np.flatnonzero(m.ravel()):
    X, cs = triangulate(j, [i0, i1])
    if X is not None:
        points[j] = X

# 3. 나머지 이미지를 PnP로 등록하고 점을 다시 triangulate
for c in sorted(set(range(N_CAM)) - {i0, i1}, key=lambda c: abs(c - 1.5)):
    ids = np.array(sorted(points))
    ok, rv, t, inl = cv2.solvePnPRansac(np.array([points[j] for j in ids]), obs[c, ids], K, None, reprojectionError=4)
    poses[c] = np.r_[rv.ravel(), t.ravel()]
    print(f"이미지 {c} 등록: inlier {len(inl)} / {len(ids)}")
    for j in range(N_PT):
        X, cs = triangulate(j, [k for k in poses])
        if X is not None:
            points[j] = X

# 4. Bundle adjustment
ids = np.array(sorted(points))
P0, X0 = np.array([poses[c] for c in range(N_CAM)]), np.array([points[j] for j in ids])
ci, pi = np.repeat(np.arange(N_CAM), len(ids)), np.tile(np.arange(len(ids)), N_CAM)
z = obs[ci, ids[pi]]

def residual(x):
    return (project(x[:6*N_CAM].reshape(-1, 6), x[6*N_CAM:].reshape(-1, 3), ci, pi) - z).ravel()

S = lil_matrix((2 * len(ci), 6 * N_CAM + 3 * len(ids)), dtype=int)
r = np.arange(len(ci))
for k in range(2):
    for d in range(6): S[2*r + k, 6*ci + d] = 1
    for d in range(3): S[2*r + k, 6*N_CAM + 3*pi + d] = 1
sol = least_squares(residual, np.r_[P0.ravel(), X0.ravel()], jac_sparsity=S, loss="cauchy", f_scale=1.0, x_scale="jac")
P1, X1 = sol.x[:6*N_CAM].reshape(-1, 6), sol.x[6*N_CAM:].reshape(-1, 3)

# 5. 평가: 정답에 Sim(3)로 정렬
def ate(P):
    A, B = np.array([center(p) for p in P]), np.array([center(p) for p in gt])
    a, b = A.mean(0), B.mean(0)
    U, D, Vt = np.linalg.svd((B - b).T @ (A - a))
    W = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = (D * np.diag(W)).sum() / ((A - a) ** 2).sum()
    return np.sqrt((((s * (U @ W @ Vt @ (A - a).T).T + b - B) ** 2).sum(1)).mean())

med = lambda x: np.median(np.linalg.norm(residual(x).reshape(-1, 2), axis=1))
print(f"복원한 점: {len(ids)}개")
print(f"reprojection error 중앙값: {med(np.r_[P0.ravel(), X0.ravel()]):.3f} -> {med(sol.x):.3f} px")
print(f"카메라 위치 오차(ATE): {ate(P0):.4f} -> {ate(P1):.4f}")
