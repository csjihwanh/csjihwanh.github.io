import numpy as np

def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def so3_exp(phi):
    th = np.linalg.norm(phi)
    W = hat(phi)
    if th < 1e-6:
        return np.eye(3) + W + W @ W / 2
    return np.eye(3) + np.sin(th) / th * W + (1 - np.cos(th)) / th**2 * W @ W

def so3_log(R):
    # quaternion을 거치면 회전각 0과 pi 근처에서도 안정적이다
    K = np.array([
        [R[0,0]-R[1,1]-R[2,2], R[0,1]+R[1,0], R[0,2]+R[2,0], R[2,1]-R[1,2]],
        [R[0,1]+R[1,0], R[1,1]-R[0,0]-R[2,2], R[1,2]+R[2,1], R[0,2]-R[2,0]],
        [R[0,2]+R[2,0], R[1,2]+R[2,1], R[2,2]-R[0,0]-R[1,1], R[1,0]-R[0,1]],
        [R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1], np.trace(R)]]) / 3
    q = np.linalg.eigh(K)[1][:, -1]     # (x, y, z, w)
    if q[3] < 0:
        q = -q
    s = np.linalg.norm(q[:3])
    return 2 * q[:3] if s < 1e-9 else 2 * np.arctan2(s, q[3]) * q[:3] / s

def left_jacobian(phi):
    th = np.linalg.norm(phi)
    W = hat(phi)
    if th < 1e-4:
        return np.eye(3) + W / 2 + W @ W / 6
    return np.eye(3) + (1 - np.cos(th)) / th**2 * W + (th - np.sin(th)) / th**3 * W @ W

def se3_exp(xi):                        # xi = (rho, phi)
    T = np.eye(4)
    T[:3, :3] = so3_exp(xi[3:])
    T[:3, 3] = left_jacobian(xi[3:]) @ xi[:3]
    return T

def se3_log(T):
    phi = so3_log(T[:3, :3])
    return np.r_[np.linalg.solve(left_jacobian(phi), T[:3, 3]), phi]

def se3_inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti

def adjoint(T):
    R, t = T[:3, :3], T[:3, 3]
    return np.block([[R, hat(t) @ R], [np.zeros((3, 3)), R]])

def interpolate(T0, T1, s):
    return T0 @ se3_exp(s * se3_log(se3_inv(T0) @ T1))

def estimate_pose(X_w, uv, K, T, iters=10):
    """reprojection error를 최소화하는 w2c pose (Gauss-Newton, 왼쪽 perturbation)"""
    for it in range(iters):
        X = X_w @ T[:3, :3].T + T[:3, 3]
        x, y, z = X.T
        r = np.c_[K[0,0]*x/z + K[0,2], K[1,1]*y/z + K[1,2]] - uv
        H, g = np.zeros((6, 6)), np.zeros(6)
        for i in range(len(X)):
            J_proj = np.array([[K[0,0]/z[i], 0, -K[0,0]*x[i]/z[i]**2],
                               [0, K[1,1]/z[i], -K[1,1]*y[i]/z[i]**2]])
            J = J_proj @ np.c_[np.eye(3), -hat(X[i])]
            H += J.T @ J
            g += J.T @ r[i]
        dx = -np.linalg.solve(H, g)
        T = se3_exp(dx) @ T
        print(f"{it}: rmse = {np.sqrt((r**2).sum(1).mean()):.6f} px")
        if np.linalg.norm(dx) < 1e-10:
            break
    return T

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
    X_w = rng.uniform(-1, 1, (50, 3))
    T_gt = se3_exp(np.array([0.3, -0.2, 4.0, 0.4, -0.5, 0.2]))
    X = X_w @ T_gt[:3, :3].T + T_gt[:3, 3]
    uv = X[:, :2] / X[:, 2:] * 500 + [320, 240]
    T0 = np.eye(4); T0[2, 3] = 5.0      # 초기값: 회전 없음, 거리 5
    T = estimate_pose(X_w, uv, K, T0)
    print("오차:", np.linalg.norm(se3_log(se3_inv(T_gt) @ T)))
