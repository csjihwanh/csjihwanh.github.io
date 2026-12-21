import numpy as np

# 1. 정육면체의 꼭짓점 8개 (월드 좌표, 한 변 2)
X_w = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)

# 2. extrinsic: y축으로 25도 돌리고, 물체를 카메라 앞 4만큼에 둔다
a = np.deg2rad(25)
R = np.array([[ np.cos(a), 0, np.sin(a)],
              [ 0,         1, 0        ],
              [-np.sin(a), 0, np.cos(a)]])
t = np.array([0, 0, 4.0])

# 3. intrinsic
K = np.array([[500, 0, 320],
              [0, 500, 240],
              [0,   0,   1.0]])

def project_pinhole(X_w, K, R, t):
    X_c = X_w @ R.T + t                 # 월드 -> 카메라
    x = X_c[:, :2] / X_c[:, 2:3]        # 깊이로 나누기
    return x * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]

def project_fisheye(X_w, K, R, t, k=(0, 0, 0, 0)):
    X_c = X_w @ R.T + t
    rho = np.linalg.norm(X_c[:, :2], axis=1)
    theta = np.arctan2(rho, X_c[:, 2])  # atan(rho/z)가 아니라 atan2
    t2 = theta ** 2
    r = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
    s = r / np.maximum(rho, 1e-12)
    return X_c[:, :2] * s[:, None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]

def unproject_pinhole(uv, depth, K, R, t):
    d = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    X_c = d * depth[:, None]
    return (X_c - t) @ R                # R^T (X_c - t)

uv = project_pinhole(X_w, K, R, t)
depth = (X_w @ R.T + t)[:, 2]
print(uv.round(1))
print(project_fisheye(X_w, K, R, t).round(1))
print("왕복 오차:", np.abs(unproject_pinhole(uv, depth, K, R, t) - X_w).max())
